from transformers import AutoTokenizer, BatchEncoding, PreTrainedTokenizerBase

class DistilBertTokenizerWrapper:
    def __init__(
        self,
        model_name : str = "distilbert-base-uncased",
        max_length : int = 256
    ):
        if max_length <= 0:
            raise ValueError("max_length must be greater than zero.")
        
        self.model_name = model_name
        self.max_length = max_length

        tokenizer = AutoTokenizer.from_pretrained(model_name)

        if tokenizer is None:
            raise RuntimeError("Failed to load the pretrained tokenizer.")

        self.tokenizer: PreTrainedTokenizerBase = tokenizer

    def encode(self, text: str) -> BatchEncoding:
        if not isinstance(text, str):
            raise TypeError("Input must be a string.")
        
        if not text.strip():
            raise ValueError("Input text can't be empty.")
        
        encoded = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt"
        )

        return encoded
    
    def encode_batch(self, texts: list[str]) -> BatchEncoding:
        if not texts:
            raise ValueError("Input batch cannot be empty.")

        if not all(isinstance(text, str) and text.strip() for text in texts):
            raise ValueError("All inputs must be non-empty strings.")
        
        encoded = self.tokenizer(
            texts,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt"
        )
        return encoded