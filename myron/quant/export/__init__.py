"""Export any Hugging Face causal LM to the quantized formats serving engines load.

`myron quant export` writes compressed-tensors checkpoints for vLLM and SGLang (through
llm-compressor) and GGUF files for llama.cpp and Ollama (through llama.cpp's converter and
quantizer), checks every export against the BF16 model in the engine that will serve it, and
writes a receipt with the source revision, versions, sizes, hashes and gate metrics.
"""
