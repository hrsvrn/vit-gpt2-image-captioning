import torch
from PIL import Image
import argparse
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, GPT2TokenizerFast

def generate_caption(image_path, model_id):
    """Generates a caption for a single image."""
    model = VisionEncoderDecoderModel.from_pretrained(model_id)
    image_processor = ViTImageProcessor.from_pretrained(model_id)
    tokenizer = GPT2TokenizerFast.from_pretrained(model_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    image = Image.open(image_path)
    if image.mode != "RGB":
        image = image.convert("RGB")
        
    pixel_values = image_processor(images=image, return_tensors="pt").pixel_values.to(device)
    
    generated_ids = model.generate(pixel_values, max_new_tokens=30)
    generated_text = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    return generated_text

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a caption for an image.")
    parser.add_argument("--image_path", type=str, required=True, help="Path to the input image.")
    parser.add_argument("--model_id", type=str, default="your-hf-username/vit-gpt2-image-captioning-coco", help="HF Hub ID of the trained model.")
    args = parser.parse_args()
    
    caption = generate_caption(args.image_path, args.model_id)
    print(f"🖼️  Image: {args.image_path}")
    print(f"🤖 Caption: {caption}")