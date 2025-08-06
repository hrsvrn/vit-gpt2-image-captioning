# scripts/upload_to_hub.py
import yaml
import os
from safetensors.torch import save_file
from huggingface_hub import HfApi, create_repo
from transformers import VisionEncoderDecoderModel

def main():
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    model_path = config['training']['output_dir']
    hf_repo_id = f"{config['hub']['username']}/{config['hub']['model_name']}"

    # Load trained model
    model = VisionEncoderDecoderModel.from_pretrained(model_path)
    
    # Save as safetensors
    safetensors_path = os.path.join(model_path, "model.safetensors")
    save_file(model.state_dict(), safetensors_path)
    if os.path.exists(os.path.join(model_path, "pytorch_model.bin")):
        os.remove(os.path.join(model_path, "pytorch_model.bin"))
    
    print(f"Model converted to safetensors at {safetensors_path}")

    # Upload to Hub
    print(f"Uploading to {hf_repo_id}...")
    create_repo(hf_repo_id, private=False, exist_ok=True)
    api = HfApi()
    api.upload_folder(
        folder_path=model_path,
        repo_id=hf_repo_id,
        repo_type="model",
    )
    print("Upload complete!")

if __name__ == "__main__":
    main()