1. Project Overview

This project includes the following stages:

Preparing the dataset (cleaning, RGB correction, face detection, splitting).

Performing baseline analysis using the pretrained model.

Fine-tuning using Triplet Loss.

Hyperparameter tuning using grid search.

Post-training evaluation on a strictly unseen evaluation set.

Generating ROC, PR, and similarity distributions.

Saving and loading trained weights.

All computations were performed only using the dataset provided in the evaluation task.
No external images or external identities were used.

2. Dataset Preparation
✔ Dataset Structure

The original dataset contained:

High-quality images (clear faces)

Low-quality images (realistic noise)

✔ My processing steps

Split high-quality images into:

Train: 80%

Validation: 20%

Evaluation set (eval_cleaned) created only using low-quality images.

To avoid train–eval mismatch:

For each identity, I selected 100 low-quality images.

Only images with detectable faces were included.

These were removed from the base eval folder.

From these 100 images:

50 were added to the updated train

50 were added to the updated validation

All images were resized to 112×112 and converted to RGB

Corrupt or unreadable images were removed.

✔ Final split
Split	Source	Count	Notes
Train	HQ + 50 LQ per identity	balanced	used for fine-tuning
Validation	HQ + 50 LQ per identity	balanced	used for early stopping
Evaluation	Only LQ images (strictly unseen)	No image used in training	
3. Model Selection

I used:

FaceNet (InceptionResnetV1) pretrained on VGGFace2
backbone = InceptionResnetV1(pretrained='vggface2').to(device)


Since Triplet Loss benefits from metric-learning space, I added a projection head:

proj = nn.Sequential(
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Linear(256, 128)
).to(device)


The final embedding size after fine-tuning = 128-D.

4. Baseline Evaluation (Before Fine-Tuning)

Performed on the evaluation-only images.

Steps:

Resize to 112×112

Extract embeddings using pretrained FaceNet

Compute:

Pairwise cosine similarity

ROC curve

Precision-Recall curve

Same/different distribution plots

Baseline Metrics
ROC-AUC: 0.57
PR-AUC: 0.30


Interpretation:
➡ Model struggles heavily on low-quality faces without fine-tuning.

5. Triplet-Loss Fine-Tuning
Triplet Dataset Construction

Anchor (A)

Positive (P)

Negative (N)

Generated dynamically per batch

Hyperparameter Tuning (Grid Search)

Search space:

margin = [0.1, 0.2, 0.3]

learning_rate = [1e-3, 1e-4]

batch_size = [16, 32]

✔ Best combination found:

margin: 0.2
learning_rate: 0.001
batch_size: 32

Training Setup

Optimizer: Adam

Loss: TripletMarginLoss(margin=0.2)

Epochs: 20–50

Early stopping based on validation accuracy

Best validation accuracy achieved: ~93%

The model checkpoint was saved.

6. Post-Training Evaluation (After Fine-Tuning)

Used the saved model to extract embeddings for same evaluation set used in baseline.

Results After Fine-Tuning

Example results:

ROC-AUC: 0.887
PR-AUC: 0.699

✔ Improvement:
Metric	Before	After	Gain
ROC-AUC	0.57	0.88	+54%
PR-AUC	0.30	0.70	+133%

Interpretation:
➡ Fine-tuning dramatically improves discrimination between same vs. different identities, especially for noisy images.
