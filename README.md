# Lego classification with CNNs
This project implements two different approaches for classifying Lego bricks. The objective is to investigate whether transfer learning improves classification performance compared to a simple CNN, and whether data quality affects classification performance. The first approach uses a baseline Convolutional Neural Network (CNN) trained directly on the dataset. The second approach uses a pretrained VGG16 model as a feature extractor.

## Data
The dataset consists of over 4500 images of Lego bricks across 20 different classes, and is designed for image classification tasks. Each class represents a specific type of Lego brick, where the goal is to classify images based on the shape and structure of the brick rather than colour. The dataset is provided in two versions: base and cropped. The base images include background information, while the cropped images focus on the Lego brick itself, with the background mostly removed. The dataset can be downloaded from Kaggle: https://www.kaggle.com/datasets/pacogarciam3/lego-brick-sorting-image-recognition. The base images should be placed in following directory:
`in/base` and the cropped images should be placed in:`in/cropped`

## Repo structure
```
Assignment3/
|
├── in/
|   ├── base                                        # input base data
|   └── cropped                                     # input cropped data
|                           
├── out/
|   ├── cnn_base_classification_report.txt          # CNN base classification report
|   ├── cnn_base_learning_curve.png                 # CNN base learning curves plot
|   ├── cnn_cropped_classification_report.txt       # CNN cropped classification report
|   ├── cnn_cropped_learning_curve.png              # CNN cropped learning curves plot
|   ├── cnnvgg16_base_classification_report.txt     # VGG16 base classification report
|   ├── cnnvgg16_base_learning_curve.png            # VGG16 base learning curves plot
|   ├── cnnvgg16_cropped_classification_report.txt  # VGG16 cropped classification report
|   └── cnnvgg16_cropped_learning_curve.png         # VGG16 cropped learning curves plot
|
├── src/
|   ├── CNN.py                                      # CNN model implementation
|   ├── CNNVGG16.py                                 # VGG16 model implementation
|   ├── load_data.py                                # data loading utilities
|   ├── main.py                                     # main pipeline
|   ├── train_CNN.py                                # CNN training & evaluation
|   └── train_CNNVGG16.py                           # VGG16 training & evaluation
|
├── README.md       
├── requirements.txt                                # python dependencies
└── setup.sh                                        # environment setup
```
## Rerunning the analysis
### 1. Set up the virtual environment and install dependencies
Run the included setup.sh script:
```
bash setup.sh
```
This will create a virtual environment and install the required packages through following steps:
```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
deactivate
```
### 2. Activate the environment
After setup, the environment must be activated before running the scripts to ensure the correct Python packages are used:
```
source venv/bin/activate
```
### 3. Run the scripts
The project is executed through a single main script to allow systematic comparison of model architecture and data quality:
```
python/src/main.py --model <model> --data <data>
```
#### Required command line arguments
The `--model` argument specifies which model to run: `CNN` (simple convolutional neural network) or `CNNVGG16` (transfer learning using VGG16).
The `--data` argument specifies which version of the dataset to use: `base` (with background) or `cropped` (image focused on Lego brick).
#### Example runs
Run simple CNN on base dataset:
```
python src/main.py --model CNN --data base
```
Run simple CNN on cropped dataset:
```
python src/main.py --model CNN --data cropped
```
Run VGG16 model on base dataset:
```
python src/main.py --model CNNVGG16 --data base
```
Run VGG16 model on cropped dataset:
```
python src/main.py --model CNNVGG16 --data cropped
```

### 4. Deactivate environment
When finished rerunning the analysis, deactivate the environment:
```
deactivate
```

## Summary of results
The performance of the models on the base and cropped data is evaluated using classification reports including precision, recall, F1-score and overall accuracy across all classes, and learning curves, which are available in `out/cnn_base_classification_report.txt`, `out/cnn_base_learning_curve.png`, `out/cnn_cropped_classification_report.txt`, `out/cnn_cropped_learning_curve.png`, `out/cnnvgg16_base_classification_report.txt`, `out/cnnvgg16_base_learning_curve.png`, `out/cnnvgg16_cropped_classification_report.txt`, `out/cnnvgg16_cropped_learning_curve.png`.

### CNN, base data
The model achieves an accuracy of 71% with moderate performance across most classes. The variation in F1-scores, ranging from 0.45 to 0.87, indicates challenges in distinguishing between certain classes. The learning curves show clear overfitting as training loss continues to decrease while validation loss increases over time, indicating that the model fails to generalise well to unseen data.

### CNN, cropped data
The model achieves an accuracy of 82%, indicating that removing background noise significantly improves performance. The learning curves still show some degree of overfitting.

### VGG16, base data
The model achieves a high accuracy of 91% outperforming the simple CNN. This demonstrates the effectiveness of transfer learning because the model can make use of pretrained features to improve performance. The learning curves have a smaller gap between training and validation accuracy, which indicates that it generalises better compared to the CNN.

### VGG16, cropped data
The model achieves an accuracy of 89% which is slightly lower than on the base data, but still significantly higher than the CNN. The learning curves indicate stable training and good generalisation. The great performance across both dataset versions suggest that the pretrained model is more robust to variations in background and less sensitive to noise than the simple CNN.

## Limitations and possible improvements
A limitation that strongly affect the results is that the CNN is relatively simple, consisting of only a few layers, which limits its ability to learn more complex and hierarchical feature representations. Therefore, the model primarily captures simpler patterns and struggle with smaller distinctions between classes. For the VGG16 model, the cropped dataset does not improve performance, so while it reduces background noise, it may also remove useful contextual information and reduce variability, which can negatively impact generalisation. Furthermore, the relatively small dataset of 916 images (approximately 45 images per class) most likely also limits performance, as the models has fewer examples to learn from. To improve the results, one could experiment with more advanced architectures or tuning of hyperparameters like learning rate and batch size. Additionally, data augmentation could be applied to increase variability and improve generalisation. 