import yaml
import torch
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments
from data_loader import get_dataloaders
from model import create_model


def main():
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    train_dataset, image_processor, tokenizer = get_dataloaders(config)
    model = create_model(config, tokenizer)
    
    training_args = Seq2SeqTrainingArguments(
        output_dir=config['training']['output_dir'],
        **config['training']  # Unpack other training args from config
    )
    
    def collate_fn(batch):
        return {
            'pixel_values': torch.stack([torch.squeeze(x['pixel_values']) for x in batch]),
            'labels': torch.tensor([x['labels'] for x in batch])
        }
    
    trainer = Seq2SeqTrainer(
        model=model,  # Fixed: removed trailing dot
        tokenizer=tokenizer,
        args=training_args,
        data_collator=collate_fn,
        train_dataset=train_dataset
    )
    
    print("Started training")
    trainer.train()
    trainer.save_model(config['training']['output_dir'])
    print("Training completed")


if __name__ == '__main__':
    main()