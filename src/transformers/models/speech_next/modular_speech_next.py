# coding=utf-8
# Copyright 2025 the HuggingFace Team. All rights reserved.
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

from ..qwen3.configuration_qwen3 import Qwen3Config
from ..qwen3.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3DecoderLayer,
    Qwen3ForCausalLM,
    Qwen3ForQuestionAnswering,
    Qwen3ForSequenceClassification,
    Qwen3ForTokenClassification,
    Qwen3MLP,
    Qwen3Model,
    Qwen3PreTrainedModel,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
)


class SpeechNextConfig(Qwen3Config):
    pass


class SpeechNextRMSNorm(Qwen3RMSNorm):
    pass


class SpeechNextMLP(Qwen3MLP):
    pass


class SpeechNextAttention(Qwen3Attention):
    pass


class SpeechNextDecoderLayer(Qwen3DecoderLayer):
    pass


class SpeechNextPreTrainedModel(Qwen3PreTrainedModel):
    pass


class SpeechNextRotaryEmbedding(Qwen3RotaryEmbedding):
    pass


class SpeechNextModel(Qwen3Model):
    pass


class SpeechNextForCausalLM(Qwen3ForCausalLM):
    pass


class SpeechNextForSequenceClassification(Qwen3ForSequenceClassification):
    pass


class SpeechNextForTokenClassification(Qwen3ForTokenClassification):
    pass


class SpeechNextForQuestionAnswering(Qwen3ForQuestionAnswering):
    pass


__all__ = [
    "SpeechNextConfig",
    "SpeechNextForCausalLM",
    "SpeechNextForQuestionAnswering",
    "SpeechNextPreTrainedModel",
    "SpeechNextModel",
    "SpeechNextForSequenceClassification",
    "SpeechNextForTokenClassification",
]
