SUPPLEMENTARY FILE 1 - PYTHON SCRIPTS

This archive contains the Python scripts retained for the Harappan seal inpainting study.

Main scripts:
- train_rfa_net_final.py: RFA-Net training script.
- train_pix2pix_final.py: Pix2Pix training script.
- train_dcgan_final.py: context-encoder / DCGAN-style training script.
- unet.py and unet_colored.py: grayscale and colorized U-Net implementations.
- deep_unet.py: residual U-Net implementation.
- ddpm_modified_more_ep.py and ddpm_modified_more_ep_colored.py: grayscale and colorized diffusion implementations.
- lightweightdiffusion.py: diffusion model utilities.
- colorize_and_augment_train_set.py: image colorization and training-image augmentation.
- create_test_masks.py: mask preparation for damaged-image examples.
- mask_generation.py: standalone boundary-anchored polygon mask generator.
- additional_evaluation.py: code for the separate additional comparison described in the response to reviewers.

The scripts require the source images to be obtained separately from the cited corpus volumes. Source photographs and trained model weights are not included. File paths and package versions may need to be adjusted for the reader's environment. The archive contains the available project scripts; model-specific settings should be checked in the relevant file before running.
