from datasets import load_dataset


from config import (
    TRAIN_PATH,
    TEST_PATH,
    CLASS_NAMES,
)

ds = load_dataset("Nattakarn/fruit-and-vegetable-image-recognition",cache_dir = "cache_dir")

class_name = ds["train"].features["label"].names
print(class_name)
for idx,name in enumerate(class_name):
    if name in CLASS_NAMES:
        print (idx , name)

target_ids = [0, 1, 13, 21]  # Replace with actual indices

def keep_target(example):
    return example["label"] in target_ids

# Filter train and test splits
train_filtered = ds["train"].filter(keep_target)
test_filtered = ds["test"].filter(keep_target)  # If there is a validation split, process similarly

# Remap labels to 0,1,2 (for 3-class classification)
id_map = {old: new for new, old in enumerate(target_ids)}
train_filtered = train_filtered.map(lambda x: {"label": id_map[x["label"]]})
test_filtered = test_filtered.map(lambda x: {"label": id_map[x["label"]]})

train_filtered.save_to_disk(TRAIN_PATH)
test_filtered.save_to_disk(TEST_PATH)