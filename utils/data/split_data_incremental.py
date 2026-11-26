"""Creates the train/val/test/replay splits (ImageSets/<split>/*.json) of the dataset.

incremental: ImageSets/inc0 ... inc8, one terrain per increment (increment 0 = asphalt, cobblegrass, grass)
joined:      ImageSets/all, all terrains at once (offline upper bound)
Every split also lists the 5 anchor images (asphalt, the reference terrain). Test images are the labelled
`eval` sequences.
"""
import argparse
import copy
import json
import os
import random
import re

parser = argparse.ArgumentParser(description='Create the dataset splits')
parser.add_argument('--robot', type=str, default='spot', choices=['spot', 'husky'])
parser.add_argument('--root_path', type=str, help='The dir path of the data.')
parser.add_argument('--footprint_masks_folder', type=str, help='Footprint folder, e.g. masks_footprint_scores.')
parser.add_argument('--mode', type=str, default='incremental', choices=['incremental', 'joined'])
args = parser.parse_args()

data_path = args.root_path
footprint_masks_folder = args.footprint_masks_folder

ANCHORS = {
    'spot': [
        "asphalt_radio_2025-09-29-14-04-50/left/1759147516071380387.pt",
        "asphalt_radio_2025-09-29-14-04-50/left/1759147630097405002.pt",
        "asphalt_radio_2025-09-29-14-04-50/left/1759147639555985349.pt",
        "asphalt_friz_2025-09-29-14-15-22/left/1759148139525971604.pt",
        "asphalt_friz_2025-09-29-14-15-22/left/1759148177164525776.pt"],
    'husky': [
        "asphalt_radio_2025-09-30-14-22-51/cam1Right/1759235041415594123.pt",
        "asphalt_radio_2_2025-09-30-14-24-45/cam1Right/1759235119315944666.pt",
        "asphalt_radio_2_2025-09-30-14-24-45/cam1Right/1759235182715255878.pt",
        "asphalt_radio_2_2025-09-30-14-24-45/cam1Right/1759235195015518732.pt",
        "asphalt_radio_2_2025-09-30-14-24-45/cam1Right/1759235206615231140.pt"],
}
anchors = ANCHORS[args.robot]

split_ratios = {'train': 0.99, 'val': 0.01}
random.seed(42)

order_test = ["eval"]
if args.mode == 'incremental':
    # terrains of every increment (the terrain order of the paper)
    order_train = [["asphalt", "cobblegrass", "grass"], ["gravel"], ["dirt"], ["stonesdense"], ["grasshigh"],
                   ["grassmedium"], ["cobblestone"], ["sand"], ["graveltiny"]]
    output_dirs = [f'inc{i}' for i in range(len(order_train))]
else:
    order_train = [["asphalt", "gravel", "grass", "cobblegrass", "graveltiny", "stonesdense", "grasshigh",
                    "grassmedium", "cobblestone", "stone", "dirt", "sand"]]
    output_dirs = ['all']


def extract_number(s):
    """Timestamp in the file name, used to sort the images of a sequence."""
    match = re.search(r'\d+', os.path.basename(s))
    return int(match.group()) if match else float('inf')


def split_dataset(file_list, ratios):
    """Splits a sequence chronologically into train (first part) and val (last part)."""
    file_list = sorted(file_list, key=extract_number)
    train_size = int(ratios['train'] * len(file_list))
    return file_list[:train_size], file_list[train_size:]


terrain_splits = {'train': {}, 'val': {}, 'test': {}}
order_train_flat = [s for sub in order_train for s in sub]

# train/val: sequences that have footprint masks, grouped by terrain
for terrain_folder in os.listdir(os.path.join(data_path, footprint_masks_folder)):
    terrain_folder_path = os.path.join(data_path, footprint_masks_folder, terrain_folder)
    if not os.path.isdir(terrain_folder_path):
        continue
    filtered_files = [os.path.join(terrain_folder, cam, file) for cam in os.listdir(terrain_folder_path)
                      for file in os.listdir(os.path.join(terrain_folder_path, cam))]
    filtered_files = sorted(filtered_files, key=extract_number)

    terrain = next((s for s in order_train_flat if terrain_folder.startswith(f"{s}_")), None)
    if terrain is None:
        continue
    train_files, val_files = split_dataset(filtered_files, split_ratios)
    if terrain in terrain_splits['train']:
        terrain_splits['train'][terrain].extend(train_files)
        terrain_splits['val'][terrain].extend(val_files)
    else:
        terrain_splits['train'][terrain] = train_files
        terrain_splits['val'][terrain] = val_files
    print(terrain, terrain_folder, len(terrain_splits['train'][terrain]))

# test: all images of the labelled evaluation sequences
for terrain_folder in os.listdir(os.path.join(data_path, 'images')):
    if any(f'{s}_' in terrain_folder for s in order_test) and "forest" not in terrain_folder:
        filtered_files = []
        for root, dirs, files in os.walk(os.path.join(data_path, 'images', terrain_folder), followlinks=True):
            for f in files:
                parts = os.path.join(root, f).split(os.sep)
                filtered_files.append(os.path.join(*parts[-3:]))  # sequence/camera/file
        filtered_files = sorted(filtered_files, key=extract_number)
        terrain = next((s for s in order_test if terrain_folder.startswith(f"{s}_")), None)
        if terrain is not None and terrain in terrain_splits['test']:
            terrain_splits['test'][terrain].extend(filtered_files)
        elif terrain is not None:
            terrain_splits['test'][terrain] = filtered_files

print(terrain_splits['train'].keys(), order_train[0])
print(terrain_splits['test'].keys())

for split_name in ['train', 'val', 'test']:
    terrain_splits[split_name]['anchor'] = anchors

for i in range(len(output_dirs)):
    os.makedirs(f"{data_path}/ImageSets/{output_dirs[i]}", exist_ok=False)

    terrain_split_copy = copy.deepcopy(terrain_splits)
    terrain_split_copy['replay'] = copy.deepcopy(terrain_split_copy['train'])
    prior_order = [x for xs in order_train[:i + 1] for x in xs]  # terrains seen up to this increment

    for terrain_folder in os.listdir(os.path.join(data_path, footprint_masks_folder)):
        terrain = next((s for s in order_train_flat if terrain_folder.startswith(f"{s}_")), None)
        if terrain is None:
            continue
        # val/replay only contain terrains seen so far, train only the terrains of this increment
        if terrain not in prior_order:
            if terrain in terrain_split_copy['val']:
                del terrain_split_copy['val'][terrain]
                del terrain_split_copy['replay'][terrain]
        if terrain not in order_train[i]:
            if terrain in terrain_split_copy['train']:
                del terrain_split_copy['train'][terrain]

    for terrain_folder in terrain_split_copy['replay']:
        random.shuffle(terrain_split_copy['replay'][terrain_folder])

    for split_name, terrain_dict in terrain_split_copy.items():
        for terrain, file_list in terrain_dict.items():
            terrain_dict[terrain] = sorted(file_list, key=extract_number)
        with open(os.path.join(f"{data_path}/ImageSets/{output_dirs[i]}", f'{split_name}.json'), 'w') as json_file:
            json.dump(terrain_dict, json_file, indent=4)

    print(f"Dataset splits saved in {output_dirs[i]}")
