# UniLatent inference modules

[RedRoman/unilatent](https://github.com/RedRoman/unilatent/tree/dc491d3c85059338ef8e5179702897bb0f37983c), revision dc491d3c85059338ef8e5179702897bb0f37983c. MIT, see LICENSE.
The import of the optional evaluation package lpips in data_3d.py and data_and_loss.py was moved under TYPE_CHECKING.
No external training, evaluation, or machine-specific loaders are needed by this route.
Wan 2.2 VAE config follows [Wan-AI/Wan2.2-TI2V-5B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/blob/main/vae/config.json).

The large-frame Wan 2.2 inference path in model_fm.py normalizes the packed features one time position at a time, stores them in frame-major order, and projects independent frames in small batches to bound memory on Ascend. Timing and FP32 normalization are unchanged.
