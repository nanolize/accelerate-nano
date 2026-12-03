# Copyright 2022 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import math
import os
from abc import ABC
from functools import partial

import torch
import torch.nn.functional as F
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss

from ..optimizer import AcceleratedOptimizer
from ..scheduler import AcceleratedScheduler
from .imports import is_megatron_lm_available
from .operations import recursively_apply, send_to_device


if is_megatron_lm_available():
    from megatron.core import mpu, tensor_parallel
    from megatron.core.distributed import DistributedDataParallel as LocalDDP
    from megatron.core.distributed import finalize_model_grads
    from megatron.core.enums import ModelType
    from megatron.core.num_microbatches_calculator import get_num_microbatches
    from megatron.core.optimizer import get_megatron_optimizer
    from megatron.core.parallel_state import get_tensor_model_parallel_group, get_tensor_model_parallel_src_rank
    from megatron.core.pipeline_parallel import get_forward_backward_func
    from megatron.core.utils import get_model_config
    from megatron.legacy.data.dataset_utils import build_train_valid_test_datasets
    from megatron.legacy.model import BertModel, T5Model
    from megatron.legacy.model.classification import Classification
    from megatron.training import (
        get_args,
        get_tensorboard_writer,
        get_tokenizer,
        print_rank_last,
    )
    from megatron.training.arguments import (
        _add_data_args,
        _add_validation_args,
        core_transformer_config_from_args,
        parse_args,
        validate_args,
    )
    from megatron.training.checkpointing import load_args_from_checkpoint, load_checkpoint, save_checkpoint
    from megatron.training.global_vars import set_global_variables
    from megatron.training.gpt_builders import gpt_builder
    from megatron.training.initialize import (
        _compile_dependencies,
        _init_autoresume,
        _initialize_distributed,
        _set_random_seed,
        set_jit_fusion_options,
        write_args_to_tensorboard,
    )
    from megatron.training.tokenizer.tokenizer import _vocab_size_with_padding
    from megatron.training.training import (
        build_train_valid_test_data_iterators,
        get_optimizer_param_scheduler,
        num_floating_point_operations,
        setup_model_and_optimizer,
        train_step,
        training_log,
    )
    from megatron.training.utils import (
        average_losses_across_data_parallel_group,
        calc_params_l2_norm,
        get_ltor_masks_and_position_ids,
    )


def _unsupported(model_type_name):
    return ValueError(f"Unsupported model type: {model_type_name}")


def model_provider_func(pre_process=True, post_process=True, add_encoder=True, add_decoder=True):
    args = get_args()
    mode = "pre-training" if args.pretraining_flag else "fine-tuning"
    if args.rank == 0:
        print(f"Building {args.model_type_name} model in the {mode} mode.")
        print(
            "The Megatron LM model weights are initialized at random in `accelerator.prepare`. "
            "Please use `accelerator.load_checkpoint` to load a pre-trained checkpoint matching the distributed setup."
        )
    config = core_transformer_config_from_args(args)
    stages = dict(pre_process=pre_process, post_process=post_process)
    if args.model_type_name == "bert":
        if args.pretraining_flag:
            return BertModel(
                config=config,
                num_tokentypes=2 if args.bert_binary_head else 0,
                add_binary_head=args.bert_binary_head,
                parallel_output=True,
                **stages,
            )
        return Classification(config=config, num_classes=args.num_labels, num_tokentypes=2, **stages)
    if args.model_type_name == "gpt":
        args.use_legacy_models = False
        return gpt_builder(args, pre_process, post_process, vp_stage=None, config=None)
    if args.model_type_name == "t5":
        return T5Model(
            config=config,
            num_tokentypes=0,
            parallel_output=True,
            add_encoder=add_encoder,
            add_decoder=add_decoder,
            **stages,
        )
    raise _unsupported(args.model_type_name)


def prepare_model_optimizer_scheduler(accelerator):
    accelerator.print("Preparing model optimizer scheduler")
    args = get_args()
    plugin = accelerator.state.megatron_lm_plugin
    if plugin.custom_prepare_model_function is not None:
        if plugin.custom_model_provider_function is None:
            raise ValueError(
                "You must provide a `custom_model_provider_function` when using a `custom_prepare_model_function`."
            )
        model = plugin.custom_prepare_model_function(plugin.custom_model_provider_function)
        optimizer = prepare_optimizer(accelerator, model)
        scheduler = prepare_scheduler(accelerator, optimizer, scheduler=None)
    else:
        provider = plugin.custom_model_provider_function
        model, optimizer, scheduler = setup_model_and_optimizer(
            model_provider_func if provider is None else provider,
            ModelType.encoder_and_decoder if args.model_type_name == "t5" else ModelType.encoder_or_decoder,
        )
    args.model_len = len(model)
    return model, optimizer, scheduler


class MegatronLMDummyDataLoader:
    """Stands for the Megatron-LM datasets in `accelerator.prepare`; `dataset_kwargs` override Megatron's data arguments."""

    def __init__(self, **dataset_kwargs):
        parser = _add_validation_args(_add_data_args(argparse.ArgumentParser()))
        self.dataset_args = vars(parser.parse_known_args()[0])
        self.dataset_args.update(dataset_kwargs)
        self.dataset_args["megatron_dataset_flag"] = True

    def set_megatron_data_args(self):
        args = get_args()
        for key, value in self.dataset_args.items():
            old_value = getattr(args, key, "")
            if old_value != value:
                print(
                    f"WARNING: MegatronLMDummyDataLoader overriding arguments for {key}:{old_value} with {key}:{value}"
                )
            setattr(args, key, value)

    def get_train_valid_test_datasets_provider(self, accelerator):
        def train_valid_test_datasets_provider(train_val_test_num_samples):
            args = get_args()
            dataset_args = {
                "data_prefix": args.data_path if isinstance(args.data_path, (list, tuple)) else [args.data_path],
                "splits_string": args.split,
                "train_valid_test_num_samples": train_val_test_num_samples,
                "seed": args.seed,
            }
            if args.model_type_name == "bert":
                dataset_args.update(max_seq_length=args.seq_length, binary_head=args.bert_binary_head)
            elif args.model_type_name == "gpt":
                dataset_args.update(max_seq_length=args.seq_length)
            elif args.model_type_name == "t5":
                dataset_args.update(
                    max_seq_length=args.encoder_seq_length,
                    max_seq_length_dec=args.decoder_seq_length,
                    dataset_type="t5",
                )
            else:
                raise _unsupported(args.model_type_name)
            train_ds, valid_ds, test_ds = build_train_valid_test_datasets(**dataset_args)
            return train_ds, valid_ds, test_ds

        custom = accelerator.state.megatron_lm_plugin.custom_megatron_datasets_provider_function
        if custom is not None:
            return custom
        # The providers of Megatron's own pretraining scripts are preferred when these are importable.
        try:
            args = get_args()
            if args.model_type_name == "bert":
                from pretrain_bert import train_valid_test_datasets_provider
            elif args.model_type_name == "gpt":
                from pretrain_gpt import train_valid_test_datasets_provider
            elif args.model_type_name == "t5":
                from pretrain_t5 import train_valid_test_datasets_provider
            else:
                return train_valid_test_datasets_provider
            train_valid_test_datasets_provider.is_distributed = True
        except ImportError:
            pass
        return train_valid_test_datasets_provider

    def build_train_valid_test_data_iterators(self, accelerator):
        args = get_args()
        provider = self.get_train_valid_test_datasets_provider(accelerator)
        if args.virtual_pipeline_model_parallel_size is None:
            train_data_iterator, valid_data_iterator, test_data_iterator = build_train_valid_test_data_iterators(
                provider
            )
            return train_data_iterator, valid_data_iterator, test_data_iterator

        # One triple of iterators per virtual pipeline stage.
        splits = [], [], []
        for i in range(getattr(args, "model_len", 0)):
            mpu.set_virtual_pipeline_model_parallel_rank(i)
            for split, iterator in zip(splits, build_train_valid_test_data_iterators(provider)):
                split.append(iterator)
        return splits


def _handle_megatron_data_iterator(accelerator, data_iterator):
    # Only the source rank of a tensor parallel group reads data: the other ranks get an endless empty iterator.
    class DummyMegatronDataloader:
        def __iter__(self):
            return self

        def __next__(self):
            return {}

    is_data_iterator_empty = data_iterator is None
    is_src_data_iterator_empty = torch.tensor(is_data_iterator_empty, dtype=torch.bool, device=accelerator.device)
    torch.distributed.broadcast(
        is_src_data_iterator_empty, get_tensor_model_parallel_src_rank(), group=get_tensor_model_parallel_group()
    )
    if not is_src_data_iterator_empty and is_data_iterator_empty:
        return DummyMegatronDataloader()
    return data_iterator


def prepare_data_loader(accelerator, dataloader):
    accelerator.print("Preparing dataloader")
    args = get_args()
    if not args.megatron_dataset_flag:
        from ..data_loader import _PYTORCH_DATALOADER_KWARGS, prepare_data_loader

        # A batch holds all the micro batches of one step.
        micro_batch_size = args.micro_batch_size * args.num_micro_batches
        kwargs = {k: getattr(dataloader, k, default) for k, default in _PYTORCH_DATALOADER_KWARGS.items()}
        if kwargs["batch_size"] is not None:
            del kwargs["batch_sampler"]
            kwargs["batch_size"] = micro_batch_size
        elif isinstance(kwargs["sampler"], torch.utils.data.BatchSampler):
            kwargs["sampler"].batch_size = micro_batch_size
        else:
            del kwargs["sampler"]
            del kwargs["shuffle"]
            del kwargs["batch_size"]
            kwargs["batch_sampler"].batch_size = micro_batch_size

        dataloader = torch.utils.data.DataLoader(dataloader.dataset, **kwargs)
        return prepare_data_loader(
            dataloader,
            accelerator.device,
            num_processes=mpu.get_data_parallel_world_size(),
            process_index=mpu.get_data_parallel_rank(),
            split_batches=False,
            put_on_device=True,
            rng_types=accelerator.rng_types.copy(),
            dispatch_batches=accelerator.dispatch_batches,
        )

    if args.consumed_samples is not None:
        args.consumed_train_samples, args.consumed_valid_samples, args.consumed_test_samples = args.consumed_samples
    else:
        args.consumed_train_samples, args.consumed_valid_samples, args.consumed_test_samples = 0, 0, 0
    args.micro_batch_size = args.micro_batch_size * args.num_micro_batches
    iterators = dataloader.build_train_valid_test_data_iterators(accelerator)
    args.micro_batch_size = args.micro_batch_size // args.num_micro_batches

    train_data_iterator, valid_data_iterator, test_data_iterator = (
        _handle_megatron_data_iterator(accelerator=accelerator, data_iterator=iterator) for iterator in iterators
    )
    return train_data_iterator, valid_data_iterator, test_data_iterator


class MegatronLMOptimizerWrapper(AcceleratedOptimizer):
    # Zeroing the gradients and stepping happen inside the engine's forward.

    def __init__(self, optimizer):
        super().__init__(optimizer, device_placement=False, scaler=None)

    def zero_grad(self, set_to_none=None):
        pass

    def step(self):
        pass

    @property
    def step_was_skipped(self):
        return self.optimizer.skipped_iter


def prepare_optimizer(accelerator, model):
    accelerator.print("Preparing optimizer")
    args = get_args()
    return get_megatron_optimizer(model, args.no_wd_decay_cond, args.scale_lr_cond, args.lr_mult)


class MegatronLMDummyScheduler:
    """Placeholder that carries the schedule's step counts; `kwargs` are further Megatron-LM scheduler arguments."""

    def __init__(self, optimizer, total_num_steps=None, warmup_num_steps=0, **kwargs):
        self.optimizer = optimizer
        self.total_num_steps = total_num_steps
        self.warmup_num_steps = warmup_num_steps
        self.kwargs = kwargs


class MegatronLMSchedulerWrapper(AcceleratedScheduler):
    def __init__(self, scheduler, optimizers):
        super().__init__(scheduler, optimizers)

    def step(self, *args, **kwargs):
        # The engine's forward steps the scheduler.
        return


def prepare_scheduler(accelerator, optimizer, scheduler):
    accelerator.print("Preparing scheduler")
    return get_optimizer_param_scheduler(optimizer)


def _broadcast_batch(keys, data_iterator):
    data = next(data_iterator) if data_iterator is not None else None
    return tensor_parallel.broadcast_data(keys, data, torch.int64)


def _masked_mean(losses, loss_mask):
    return torch.sum(losses.float().view(-1) * loss_mask.reshape(-1)) / loss_mask.sum()


class AbstractTrainStep(ABC):
    def __init__(self, name):
        super().__init__()
        self.name = name

    def get_batch_func(self, accelerator, megatron_dataset_flag):
        pass

    def get_forward_step_func(self):
        pass

    def get_loss_func(self, accelerator):
        pass

    def _set_model_output_class(self, args, class_name):
        self.model_output_class = None
        if args.model_return_dict:
            import transformers.modeling_outputs

            self.model_output_class = getattr(transformers.modeling_outputs, class_name)


class BertTrainStep(AbstractTrainStep):
    def __init__(self, accelerator, args):
        super().__init__("BertTrainStep")
        self.get_batch = self.get_batch_func(accelerator, args.megatron_dataset_flag)
        self.loss_func = self.get_loss_func(accelerator, args.pretraining_flag, args.num_labels)
        self.forward_step = self.get_forward_step_func(args.pretraining_flag, args.bert_binary_head)
        self._set_model_output_class(args, "SequenceClassifierOutput")

    def get_batch_func(self, accelerator, megatron_dataset_flag):
        def get_batch_megatron(data_iterator):
            data_b = _broadcast_batch(
                ["text", "types", "labels", "is_random", "loss_mask", "padding_mask"], data_iterator
            )
            return (
                data_b["text"].long(),
                data_b["types"].long(),
                data_b["is_random"].long(),
                data_b["loss_mask"].float(),
                data_b["labels"].long(),
                data_b["padding_mask"].long(),
            )

        def get_batch_transformer(data_iterator):
            data = send_to_device(next(data_iterator), torch.cuda.current_device())
            types = data["token_type_ids"].long() if "token_type_ids" in data else None
            lm_labels = loss_mask = None
            if "labels" in data:
                lm_labels = data["labels"].long()
                loss_mask = (data["labels"] != -100).to(torch.float)
            sentence_order = data["next_sentence_label"].long() if "next_sentence_label" in data else None
            return (
                data["input_ids"].long(),
                types,
                sentence_order,
                loss_mask,
                lm_labels,
                data["attention_mask"].long(),
            )

        custom = accelerator.state.megatron_lm_plugin.custom_get_batch_function
        if custom is not None:
            return custom
        if not megatron_dataset_flag:
            return get_batch_transformer
        try:
            from pretrain_bert import get_batch

            return get_batch
        except ImportError:
            return get_batch_megatron

    def get_loss_func(self, accelerator, pretraining_flag, num_labels):
        def loss_func_pretrain(loss_mask, sentence_order, output_tensor):
            lm_loss_, sop_logits = output_tensor
            lm_loss = _masked_mean(lm_loss_, loss_mask.float())

            if sop_logits is None:
                averaged_losses = average_losses_across_data_parallel_group([lm_loss])
                return lm_loss, {"lm loss": averaged_losses[0]}
            sop_loss = F.cross_entropy(sop_logits.view(-1, 2).float(), sentence_order.view(-1), ignore_index=-1)
            sop_loss = sop_loss.float()
            averaged_losses = average_losses_across_data_parallel_group([lm_loss, sop_loss])
            return lm_loss + sop_loss, {"lm loss": averaged_losses[0], "sop loss": averaged_losses[1]}

        def loss_func_finetune(labels, logits):
            if num_labels == 1:
                loss = MSELoss()(logits.view(-1), labels.view(-1))
            elif self.num_labels > 1 and (labels.dtype in (torch.long, torch.int)):
                loss = CrossEntropyLoss()(logits.view(-1, num_labels), labels.view(-1))
            else:
                loss = BCEWithLogitsLoss()(logits, labels)
            averaged_losses = average_losses_across_data_parallel_group([loss])
            return loss, {"loss": averaged_losses[0]}

        custom = accelerator.state.megatron_lm_plugin.custom_loss_function
        if custom is not None:
            return custom
        return loss_func_pretrain if pretraining_flag else loss_func_finetune

    def get_forward_step_func(self, pretraining_flag, bert_binary_head):
        def forward_step(data_iterator, model):
            tokens, types, sentence_order, loss_mask, labels, padding_mask = self.get_batch(data_iterator)
            if not bert_binary_head:
                types = None
            if pretraining_flag:
                output_tensor = model(tokens, padding_mask, tokentype_ids=types, lm_labels=labels)
                return output_tensor, partial(self.loss_func, loss_mask, sentence_order)
            logits = model(tokens, padding_mask, tokentype_ids=types)
            return logits, partial(self.loss_func, labels)

        return forward_step


class GPTTrainStep(AbstractTrainStep):
    def __init__(self, accelerator, args):
        super().__init__("GPTTrainStep")
        self.get_batch = self.get_batch_func(accelerator, args.megatron_dataset_flag)
        self.loss_func = self.get_loss_func(accelerator)
        self.forward_step = self.get_forward_step_func()
        if args.vocab_file is not None:
            tokenizer = get_tokenizer()
            self.eod_token = tokenizer.eod
        self.eod_token = args.eos_token_id
        self.pad_token = args.eos_token_id
        self.reset_position_ids = args.reset_position_ids
        self.reset_attention_mask = args.reset_attention_mask
        self.eod_mask_loss = args.eod_mask_loss
        self._set_model_output_class(args, "CausalLMOutputWithCrossAttentions")

    def get_batch_func(self, accelerator, megatron_dataset_flag):
        def shift_and_mask(tokens_):
            # The labels are the tokens moved one position to the left.
            labels = tokens_[:, 1:].contiguous()
            tokens = tokens_[:, :-1].contiguous()
            attention_mask, loss_mask, position_ids = get_ltor_masks_and_position_ids(
                tokens,
                eod_token=self.eod_token,
                pad_token=self.eod_token,
                reset_position_ids=self.reset_position_ids,
                reset_attention_mask=self.reset_attention_mask,
                eod_mask_loss=self.eod_mask_loss,
                pad_mask_loss=True,
            )
            return tokens, labels, loss_mask, attention_mask, position_ids

        def get_batch_megatron(data_iterator):
            return shift_and_mask(_broadcast_batch(["text"], data_iterator)["text"].long())

        def get_batch_transformer(data_iterator):
            data = {"input_ids": next(data_iterator)["input_ids"]}
            data = send_to_device(data, torch.cuda.current_device())
            tokens_ = data["input_ids"].long()
            padding = torch.zeros((tokens_.shape[0], 1), dtype=tokens_.dtype, device=tokens_.device) + self.eod_token
            return shift_and_mask(torch.concat([tokens_, padding], dim=1))

        custom = accelerator.state.megatron_lm_plugin.custom_get_batch_function
        if custom is not None:
            return custom
        if not megatron_dataset_flag:
            return get_batch_transformer
        try:
            from pretrain_gpt import get_batch

            return get_batch
        except ImportError:
            return get_batch_megatron

    def get_loss_func(self, accelerator):
        args = get_args()

        def loss_func(loss_mask, output_tensor):
            if args.return_logits:
                losses, logits = output_tensor
            else:
                losses = output_tensor
            losses = losses.float()
            loss_mask = loss_mask.view(-1).float()
            if args.context_parallel_size > 1:
                loss = torch.cat([torch.sum(losses.view(-1) * loss_mask).view(1), loss_mask.sum().view(1)])
                torch.distributed.all_reduce(loss, group=mpu.get_context_parallel_group())
                loss = loss[0] / loss[1]
            else:
                loss = torch.sum(losses.view(-1) * loss_mask) / loss_mask.sum()

            if args.check_for_nan_in_loss_and_grad:
                global_rank = torch.distributed.get_rank()
                assert not loss.isnan(), (
                    f"Rank {global_rank}: found NaN in local forward loss calculation. "
                    f"Device: {torch.cuda.current_device()}, node: {os.uname()[1]}"
                )

            averaged_loss = average_losses_across_data_parallel_group([loss])
            output_dict = {"lm loss": averaged_loss[0]}
            if args.return_logits:
                output_dict.update({"logits": logits})
            return loss, output_dict

        custom = accelerator.state.megatron_lm_plugin.custom_loss_function
        return loss_func if custom is None else custom

    def get_forward_step_func(self):
        def forward_step(data_iterator, model):
            tokens, labels, loss_mask, attention_mask, position_ids = self.get_batch(data_iterator)
            output_tensor = model(tokens, position_ids, attention_mask, labels=labels)
            return output_tensor, partial(self.loss_func, loss_mask)

        return forward_step


class T5TrainStep(AbstractTrainStep):
    def __init__(self, accelerator, args):
        super().__init__("T5TrainStep")
        self.get_batch = self.get_batch_func(accelerator, args.megatron_dataset_flag)
        self.loss_func = self.get_loss_func(accelerator)
        self.forward_step = self.get_forward_step_func()
        self._set_model_output_class(args, "Seq2SeqLMOutput")

    # The masks below are True where attention is not allowed.

    @staticmethod
    def attn_mask_postprocess(attention_mask):
        # [b, s] -> [b, s, s]
        return attention_mask.unsqueeze(1) * attention_mask.unsqueeze(2) < 0.5

    @staticmethod
    def get_decoder_mask(seq_length, device):
        return torch.tril(torch.ones((1, seq_length, seq_length), device=device)) < 0.5

    @staticmethod
    def get_enc_dec_mask(attention_mask, dec_seq_length, device):
        # [b, s] -> [b, dec_seq_length, s]
        batch_size, _ = attention_mask.shape
        return torch.ones((batch_size, dec_seq_length, 1), device=device) * attention_mask.unsqueeze(1) < 0.5

    def get_batch_func(self, accelerator, megatron_dataset_flag):
        def get_batch_megatron(data_iterator):
            data_b = _broadcast_batch(
                ["text_enc", "text_dec", "labels", "loss_mask", "enc_mask", "dec_mask", "enc_dec_mask"], data_iterator
            )
            return (
                data_b["text_enc"].long(),
                data_b["text_dec"].long(),
                data_b["loss_mask"].float(),
                data_b["labels"].long(),
                data_b["enc_mask"] < 0.5,
                data_b["dec_mask"] < 0.5,
                data_b["enc_dec_mask"] < 0.5,
            )

        def get_batch_transformer(data_iterator):
            data = send_to_device(next(data_iterator), torch.cuda.current_device())
            tokens_enc = data["input_ids"].long()
            labels = data["labels"].long()
            loss_mask = (labels != -100).to(torch.float)
            if "decoder_input_ids" in data:
                tokens_dec = data["decoder_input_ids"].long()
            else:
                # The decoder reads the labels shifted right behind a start token 0.
                tokens_dec = labels.new_zeros(labels.shape, device=labels.device, dtype=torch.long)
                tokens_dec[..., 1:] = labels[..., :-1].clone()
                tokens_dec[..., 0] = 0
                tokens_dec.masked_fill_(tokens_dec == -100, 0)
            attention_mask = data["attention_mask"].long()
            dec_length, device = tokens_dec.shape[1], tokens_dec.device
            enc_mask = T5TrainStep.attn_mask_postprocess(attention_mask)
            dec_mask = T5TrainStep.get_decoder_mask(dec_length, device)
            enc_dec_mask = T5TrainStep.get_enc_dec_mask(attention_mask, dec_length, device)
            return tokens_enc, tokens_dec, loss_mask, labels, enc_mask, dec_mask, enc_dec_mask

        custom = accelerator.state.megatron_lm_plugin.custom_get_batch_function
        if custom is not None:
            return custom
        if not megatron_dataset_flag:
            return get_batch_transformer
        try:
            from pretrain_t5 import get_batch

            return get_batch
        except ImportError:
            return get_batch_megatron

    def get_loss_func(self, accelerator):
        def loss_func(loss_mask, output_tensor):
            lm_loss = _masked_mean(output_tensor, loss_mask)
            averaged_losses = average_losses_across_data_parallel_group([lm_loss])
            return lm_loss, {"lm loss": averaged_losses[0]}

        custom = accelerator.state.megatron_lm_plugin.custom_loss_function
        return loss_func if custom is None else custom

    def get_forward_step_func(self):
        def forward_step(data_iterator, model):
            tokens_enc, tokens_dec, loss_mask, lm_labels, enc_mask, dec_mask, enc_dec_mask = self.get_batch(
                data_iterator
            )
            output_tensor = model(
                tokens_enc, tokens_dec, enc_mask, dec_mask, enc_dec_mask, tokentype_ids=None, lm_labels=lm_labels
            )
            return output_tensor, partial(self.loss_func, loss_mask)

        return forward_step


def finish_mpu_init():
    args = get_args()
    _initialize_distributed(None, None, None)
    if args.rank == 0:
        print(f"> setting random seeds to {args.seed} ...")
    _set_random_seed(args.seed, args.data_parallel_random_init)


def initialize(accelerator, extra_args_provider=None, args_defaults=None):
    if args_defaults is None:
        args_defaults = {}
    accelerator.print("Initializing Megatron-LM")
    assert torch.cuda.is_available(), "Megatron requires CUDA."

    args = parse_args(extra_args_provider, ignore_unknown_args=True)

    for key, value in args_defaults.items():
        if getattr(args, key, None) is not None and args.rank == 0:
            print(
                f"WARNING: overriding default arguments for {key}:{getattr(args, key)} with {key}:{value}",
                flush=True,
            )
        setattr(args, key, value)

    if args.use_checkpoint_args or args_defaults.get("use_checkpoint_args", False):
        assert args.load is not None, "--use-checkpoints-args requires --load argument"
        load_args_from_checkpoint(args)

    validate_args(args)
    set_global_variables(args, build_tokenizer=False)
    finish_mpu_init()
    _init_autoresume()
    _compile_dependencies()
    set_jit_fusion_options()

    args = get_args()
    if getattr(args, "padded_vocab_size", None) is None:
        args.padded_vocab_size = _vocab_size_with_padding(args.orig_vocab_size, args)
    args.bert_binary_head = bool(args.model_type_name == "bert" and args.pretraining_flag and args.num_labels == 2)
    args.iteration = 0


class MegatronEngine(torch.nn.Module):
    """The prepared model: one forward runs a whole Megatron-LM training step (backward, optimizer and scheduler included) or an evaluation step."""

    def __init__(self, accelerator, model, optimizer, scheduler):
        super().__init__()
        self.module = model
        self.base_model = model[0]
        self.optimizer = optimizer
        self.scheduler = scheduler
        args = get_args()
        plugin = accelerator.state.megatron_lm_plugin
        if plugin.custom_train_step_class is not None:
            self.train_step_handler = plugin.custom_train_step_class(args, **plugin.custom_train_step_kwargs)
        elif args.model_type_name == "bert":
            self.train_step_handler = BertTrainStep(accelerator, args)
        elif args.model_type_name == "gpt":
            self.train_step_handler = GPTTrainStep(accelerator, args)
        elif args.model_type_name == "t5":
            self.train_step_handler = T5TrainStep(accelerator, args)
        else:
            raise _unsupported(args.model_type_name)
        self.optimizer.skipped_iter = False

        self.total_loss_dict = {}
        self.eval_total_loss_dict = {}
        self.iteration = 0
        self.report_memory_flag = True
        self.num_floating_point_operations_so_far = 0
        self.module_config = None
        if args.tensorboard_dir is not None:
            write_args_to_tensorboard()

    def get_module_config(self):
        args = get_args()
        config = get_model_config(self.module[0])
        single = len(self.module) == 1

        config.grad_scale_func = self.optimizer.scale_loss
        if isinstance(self.module[0], LocalDDP) and args.overlap_grad_reduce:
            assert config.no_sync_func is None, (
                "When overlap_grad_reduce is True, config.no_sync_func must be None; "
                "a custom no_sync_func is not supported when overlapping grad-reduce"
            )
            config.no_sync_func = [model_chunk.no_sync for model_chunk in self.module]
            if single:
                config.no_sync_func = config.no_sync_func[0]
            if args.delay_grad_reduce:
                config.grad_sync_func = [model_chunk.start_grad_sync for model_chunk in self.module]
                if single:
                    config.grad_sync_func = config.grad_sync_func[0]
        if args.overlap_param_gather and args.delay_param_gather:
            config.param_sync_func = [
                lambda x: self.optimizer.finish_param_sync(model_index, x) for model_index in range(len(self.module))
            ]
            if single:
                config.param_sync_func = config.param_sync_func[0]
        config.finalize_model_grads_func = finalize_model_grads
        return config

    def _set_mode(self, mode):
        for model_module in self.module:
            getattr(model_module, mode)()
        if self.module_config is None:
            self.module_config = self.get_module_config()

    def train(self):
        self._set_mode("train")
        self.log_eval_results()

    def eval(self):
        self._set_mode("eval")

    def get_batch_data_iterator(self, batch_data):
        args = get_args()
        if len(batch_data) == 0:
            return [None] * len(self.module) if len(self.module) > 1 else None
        if args.num_micro_batches > 1:
            size = args.micro_batch_size
            data_chunks = [
                {k: v[i * size : (i + 1) * size] for k, v in batch_data.items()}
                for i in range(args.num_micro_batches)
            ]
        else:
            data_chunks = [batch_data]
        if len(self.module) > 1:
            return [iter(data_chunks) for _ in range(len(self.module))]
        return iter(data_chunks)

    def train_step(self, **batch_data):
        batch_data_iterator = self.get_batch_data_iterator(batch_data)

        loss_reduced, skipped_iter, _, _, _, grad_norm, num_zeros_in_grad = train_step(
            forward_step_func=self.train_step_handler.forward_step,
            data_iterator=batch_data_iterator,
            model=self.module,
            optimizer=self.optimizer,
            opt_param_scheduler=self.scheduler,
            config=self.module_config,
            forward_backward_func=get_forward_backward_func(),
        )
        self.optimizer.skipped_iter = skipped_iter == 1
        return loss_reduced, skipped_iter, grad_norm, num_zeros_in_grad

    def eval_step(self, **batch_data):
        args = get_args()
        batch_data_iterator = self.get_batch_data_iterator(batch_data)
        forward_backward_func = get_forward_backward_func()
        loss_dicts = forward_backward_func(
            forward_step_func=self.train_step_handler.forward_step,
            data_iterator=batch_data_iterator,
            model=self.module,
            num_microbatches=get_num_microbatches(),
            seq_length=args.seq_length,
            micro_batch_size=args.micro_batch_size,
            forward_only=True,
        )
        if args.empty_unused_memory_level >= 1:
            torch.cuda.empty_cache()

        args.consumed_valid_samples += (
            mpu.get_data_parallel_world_size() * args.micro_batch_size * get_num_microbatches()
        )

        if not mpu.is_pipeline_last_stage(ignore_virtual=True):
            return {}
        # Scalars are averaged over the micro batches, other values concatenated.
        loss_reduced = {}
        for key in loss_dicts[0]:
            values = [x[key] for x in loss_dicts]
            if len(values[0].shape) == 0:
                loss_reduced[key] = sum(values) / len(values)
            else:
                loss_reduced[key] = torch.concat(values)
        return loss_reduced

    def forward(self, **batch_data):
        args = get_args()
        if self.module[0].training:
            loss_dict, skipped_iter, grad_norm, num_zeros_in_grad = self.train_step(**batch_data)
            self.iteration += 1
            batch_size = mpu.get_data_parallel_world_size() * args.micro_batch_size * get_num_microbatches()
            args.consumed_train_samples += batch_size
            self.num_floating_point_operations_so_far += num_floating_point_operations(args, batch_size)
            if args.tensorboard_dir is not None:
                loss_scale = self.optimizer.get_loss_scale().item()
                params_norm = None
                if args.log_params_norm:
                    params_norm = calc_params_l2_norm(self.model)
                self.report_memory_flag = training_log(
                    loss_dict,
                    self.total_loss_dict,
                    self.optimizer.param_groups[0]["lr"],
                    self.iteration,
                    loss_scale,
                    self.report_memory_flag,
                    skipped_iter,
                    grad_norm,
                    params_norm,
                    num_zeros_in_grad,
                )
        else:
            loss_dict = self.eval_step(**batch_data)
            if args.tensorboard_dir is not None:
                totals = self.eval_total_loss_dict
                for key in loss_dict:
                    totals[key] = totals.get(key, torch.cuda.FloatTensor([0.0])) + loss_dict[key]
                    totals[key + "_num_iters"] = totals.get(
                        key + "_num_iters", torch.cuda.FloatTensor([0.0])
                    ) + torch.cuda.FloatTensor([1.0])

        loss = torch.tensor(0.0, device=torch.cuda.current_device())
        for key in loss_dict:
            if len(loss_dict[key].shape) == 0:
                loss += loss_dict[key]

        logits = loss_dict["logits"] if "logits" in loss_dict else None
        if self.train_step_handler.model_output_class is not None:
            return self.train_step_handler.model_output_class(loss=loss, logits=logits)
        return loss

    def log_eval_results(self):
        args = get_args()
        if args.tensorboard_dir is None or self.iteration == 0:
            return
        args = get_args()
        writer = get_tensorboard_writer()
        string = f"validation loss at iteration {self.iteration} | "
        for key in self.eval_total_loss_dict:
            if key.endswith("_num_iters"):
                continue
            value = self.eval_total_loss_dict[key] / self.eval_total_loss_dict[key + "_num_iters"]
            string += f"{key} value: {value} | "
            ppl = math.exp(min(20, value.item()))
            if args.pretraining_flag:
                string += f"{key} PPL: {ppl} | "
            if writer:
                writer.add_scalar(f"{key} validation", value.item(), self.iteration)
                if args.pretraining_flag:
                    writer.add_scalar(f"{key} validation ppl", ppl, self.iteration)

        rule = "-" * (len(string) + 1)
        for line in (rule, string, rule):
            print_rank_last(line)
        self.eval_total_loss_dict = {}

    def save_checkpoint(self, output_dir):
        self.log_eval_results()
        args = get_args()
        args.save = output_dir
        torch.distributed.barrier()
        save_checkpoint(
            self.iteration,
            self.module,
            self.optimizer,
            self.scheduler,
            num_floating_point_operations_so_far=self.num_floating_point_operations_so_far,
        )
        torch.distributed.barrier()

    def load_checkpoint(self, input_dir):
        args = get_args()
        args.load = input_dir
        args.consumed_train_samples = 0
        args.consumed_valid_samples = 0
        torch.distributed.barrier()
        self.iteration, self.num_floating_point_operations_so_far = load_checkpoint(
            self.module, self.optimizer, self.scheduler
        )
        torch.distributed.barrier()
        if args.fp16 and self.iteration == 0:
            self.optimizer.reload_model_params()


def avg_losses_across_data_parallel_group(losses):
    return average_losses_across_data_parallel_group(losses)


def gather_across_data_parallel_groups(tensor):
    def _gpu_gather_one(tensor):
        if tensor.ndim == 0:
            tensor = tensor.clone()[None]
        group = mpu.get_data_parallel_group()
        output_tensors = [torch.empty_like(tensor) for _ in range(torch.distributed.get_world_size(group=group))]
        torch.distributed.all_gather(output_tensors, tensor, group=group)
        return torch.cat(output_tensors, dim=0)

    return recursively_apply(_gpu_gather_one, tensor, error_on_other_type=True)
