from transformers import VisionEncoderDecoderModel

def create_model(config,tokenizer):
    model=VisionEncoderDecoderModel.from_encoder_decoder_pretrained(
        config['model']['encoder_model'],
        config['model']['decoder_name'],
        attn_implementation=config['model']['attn_implementation'],
        device_map="auto"
    )
    model.config.decoder_start_token_id=tokenizer.bos_token_id
    model.config.pad_token_id=tokenizer.pad_token_id
    model.config.eos_token_id=tokenizer.eos_token_id
    model.config.decoder.add_cross_attention=True
    return model
