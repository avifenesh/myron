"""Text-only, cache-free Inkling-2-Small streaming with ExLlamaV3."""

from exllamav3.architecture.inkling2_loop import Inkling2LoopConfig, Inkling2LoopModel


class Inkling2SmallConfig(Inkling2LoopConfig):
    arch_string = "Inkling2ForConditionalGeneration"

    def text_model(self):
        if self.loop_layer_map() or self.layers_per_block != 6 or self.num_hidden_layers != 48:
            raise ValueError("Expected the non-looping Inkling-2-Small backbone")
        return Inkling2LoopModel(self, swa_full=True)
