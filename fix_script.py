with open("scripts/run_precompute_features.py", "r") as f:
    code = f.read()

# Fix the vision encoder
code = code.replace(
    'Virchow2Encoder.from_pretrained(arch_cfg["vision_encoder"]["huggingface_id"])',
    'Virchow2Encoder.from_pretrained(arch_cfg)'
)

# Fix the text encoder
code = code.replace(
    'BioClinicalBERTEncoder.from_pretrained(arch_cfg["text_encoder"]["huggingface_id"])',
    'BioClinicalBERTEncoder.from_pretrained(arch_cfg)'
)

with open("scripts/run_precompute_features.py", "w") as f:
    f.write(code)
print("Script fixed!")
