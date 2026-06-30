# Safetensors Parser (Java)

Learning-oriented Java project that reads model artifacts from a Hugging Face-like directory, parses `.safetensors`, `tokenizer.json`, and `tokenizer_config.json`, and prints basic metadata to the command line.

## What it does

- Reads safetensors header length (first 8 bytes, little-endian)
- Parses safetensors header JSON entries into Java records
- Separates tensor entries from `__metadata__`
- Parses `tokenizer.json` (model type, vocab size, merges, tokenizer components, and vocabulary tokens)
- Parses `tokenizer_config.json` (tokenizer class, max length, special tokens)
- Prints file-level and tokenizer-level information including vocabulary entries (id -> token)

## Package

All code is under:

`cz.vicher.ai`

## Run

```powershell
mvn test
mvn -q exec:java "-Dexec.args=C:/Users/vichermi/models/tiny-random-gpt2"
```

You can pass either:

- model directory (recommended), or
- direct path to `.safetensors` file (tokenizer files are resolved from the same directory)

## Main classes

- `src/main/java/cz/vicher/ai/Main.java` - CLI entry point and artifact resolution
- `src/main/java/cz/vicher/ai/SafetensorsParser.java` - `.safetensors` binary + JSON parser
- `src/main/java/cz/vicher/ai/TokenizerParser.java` - `tokenizer.json` and `tokenizer_config.json` parsers
- `src/main/java/cz/vicher/ai/SafetensorsFile.java` - parsed safetensors model
- `src/main/java/cz/vicher/ai/TensorInfo.java` - tensor metadata model
- `src/main/java/cz/vicher/ai/TokenizerJsonInfo.java` - parsed tokenizer JSON model
- `src/main/java/cz/vicher/ai/TokenizerConfigInfo.java` - parsed tokenizer config model

## Notes

This parser is intentionally small for learning. It validates safetensors structure and offsets and extracts tokenizer metadata but does not decode full tensor/token content into numeric arrays yet.
