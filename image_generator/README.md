
# Visual Task Factory - Member 1
## Image Generation and Ground Truth Dataset

### 1. Overview
This module generates synthetic visual reasoning images
and their corresponding ground-truth metadata.

### 2. Technologies
- Python
- Pillow
- NumPy
- JSON

### 3. Project Structure

visual-task-factory/
├── image_generator/
│   └── generator.py
├── data/
│   ├── images/
│   └── metadata/
├── tests/
│   ├── validate_dataset.py
│   └── test_reproducibility.py
└── requirements.txt

### 4. Generated Dataset
- Total images: 50
- Image dimensions: 512 x 512
- Formats: PNG and JSON
- Shapes: Circle, Square, Triangle
- Colours: Red, Blue, Green, Yellow, Orange, Purple
- Difficulty: Easy, Medium, Hard

### 5. Metadata Fields
Each JSON file contains:
- image_id
- image_path
- seed
- difficulty
- canvas_size
- objects

Each object contains:
- id
- type
- color
- center
- size
- bbox

### 6. How to Run

Install dependencies:

pip install -r requirements.txt

Generate images:

python image_generator/generator.py

Validate dataset:

python tests/validate_dataset.py

Test reproducibility:

python tests/test_reproducibility.py

### 7. Validation
The current dataset contains 50 PNG images and
50 corresponding JSON metadata files.

All current automated validation checks passed.
The reproducibility test also passed for all 100 files.

### 8. Output
Images are stored in data/images/
Metadata is stored in data/metadata/
