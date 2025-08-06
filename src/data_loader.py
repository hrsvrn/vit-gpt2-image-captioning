from datasets import load_dataset
from transformers import ViTImageProcessor, GPT2TokenizerFast

def get_dataloaders(config):
    """Loads and preprocesses the dataset."""
    dataset = load_dataset(config['data']['dataset_name'], config['data']['dataset_config'])
    train_dataset = dataset["train"]

    image_processor = ViTImageProcessor.from_pretrained(config['model']['encoder_name'])
    tokenizer = GPT2TokenizerFast.from_pretrained(config['model']['decoder_name'])
    tokenizer.pad_token = tokenizer.eos_token

    def preprocess(examples):
        pixel_values = image_processor(images=examples["image"], return_tensors="pt").pixel_values
        captions = [caption[0] for caption in examples["captions"]]
        labels = tokenizer(captions, padding="max_length", truncation=True, max_length=config['data']['max_length']).input_ids
        return {"pixel_values": pixel_values, "labels": labels}

    # Use a small subset for quick testing
    processed_dataset = train_dataset.select(range(1000)).map(
        preprocess,
        batched=True,
        remove_columns=train_dataset.column_names
    )
    
    return processed_dataset, image_processor, tokenizer