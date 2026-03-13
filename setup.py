from setuptools import setup, find_packages

setup(
    name="t2audio-lab",
    version="0.1.0",
    description="Text-to-Audio Lab with AudioLDM/AudioLDM2 and LoRA training",
    author="t2audio-lab",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.2.0",
        "torchaudio>=2.2.0",
        "diffusers>=0.36.0,<0.37.0",
        "transformers>=4.44.0,<4.48.0",
        "accelerate>=0.30.0",
        "gradio>=5.0.0",
        "soundfile>=0.12.1",
        "numpy>=1.24.0",
        "PyYAML>=6.0",
        "tqdm>=4.66.0",
    ],
)