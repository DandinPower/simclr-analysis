# Artificial Intelligence NYCU Spr2026
## Project #2
**Due:** 5/3/2026

## Objective
The objective for this project is to experiment with building and evaluating a foundation model for representation learning using a self-supervised learning (SSL) approach.

To allow sufficient time for experiments, the project starts with:
- a simple backbone model: **ResNet-18**
- a small-image dataset: **CIFAR-10** with **32x32** images

Once the baseline model is working, you can then try variations.

---

# Basics of the SimCLR Method Using Contrastive Learning

- As mentioned in class, the figure shown in the handout illustrates the basic concept of **SimCLR**.
- This project focuses on the **first version of SimCLR**.
- The original paper is available at: https://arxiv.org/abs/2002.05709

## SimCLR Training Network
The SimCLR training network includes:
- the **backbone**  
  - in this project: a modified **ResNet-18**, excluding the fully connected layer at the end
- a **projector head**  
  - in the original paper: a **two-layer multi-layer perceptron**

## Data Augmentation Setup
For a batch size of **N** source images:
- two independent augmentations are generated
- the effective batch size becomes **2N**

Common transforms include:
- random crop
- horizontal flip
- color jitter
- random grayscale

A **normalization** step at the end is required.

## Loss Function: NT-Xent Loss
The loss function used is called **NT-Xent loss** in the original paper.

The basic idea:
- Consider an image `x` in the batch after augmentation.
- There are `2N - 1` other images in the batch.
- The task is to identify the **mate** of `x`, meaning the other image in the batch generated from the same source image.

### NT-Xent Computation
- For all images in a batch, normalize their output vectors after the projector head.
- Compute their pairwise **cosine similarity**.
- For each `x`, you obtain `2N - 1` similarities with the other images.
- Divide the similarities by a **temperature** parameter.
- Compute the **softmax** values.
- The loss for `x` is the negative log of the softmax value of its mate.

This is equivalent to **cross-entropy loss** if we treat "finding the mate of `x`" as a classification problem.

The batch loss is:
- the average loss over all images in the batch

## Representation After SSL Training
Once SSL training is finished:
- discard the **projector head**
- the desired **representation** is the output of the **backbone**

For ResNet-18, this is the output:
- after the final **global average pooling**
- and **flatten** layers

## Batch Size Effect
For SimCLR, batch size affects training more than in regular supervised learning.

A larger batch size:
- provides more variety of negative samples
- allows more effective learning

---

# More Notes About SSL Training and Evaluation

## Linear Probing
The standard evaluation is to:
- attach a linear fully connected layer after the encoder output
- use it for a classification task

This method is called **linear probing**:
- freeze the encoder weights
- train only the final linear layer

This gives an indication of the quality of the learned representation.

## Loss Curve vs Actual Representation Quality
Although the loss curve usually decreases during training, it is **not a good indicator** of SSL learning performance.

This is because:
- the loss is not the same as the actual downstream objective

## kNN Monitor
A common way to observe the actual quality of the learned representation during training is **kNN monitor**:
- perform **k-nearest-neighbor classification** on the test set
- use the current representations of the training set

Important:
- use the **encoder outputs**
- do **not** use the projector outputs

You should see that:
- the **kNN accuracy increases** during training

---

# Practical Notes About Implementation

- There should be ample open-source SimCLR samples that you can reference.
- You may also use AI to guide implementation.
- Make sure to mention these in your report.

## Training Requirement
- All models must be trained **from scratch**
- **No pretrained weights**

## ResNet-18 Modification for CIFAR-10
To use ResNet-18 for CIFAR-10, modify the first layers to avoid too much downsampling at the beginning.

Standard practice:
- change the first convolution layer:
  - kernel size: **3x3** instead of **7x7**
  - stride: **1**
  - padding: **1**
- change the max-pooling layer after the first convolution layer to:
  - an **identity layer**

---

# Initial Settings and Hyperparameters

You may modify these in your experiments.

- **Optimizer:** Adam
- **Learning rate:** `3e-4`
- **Weight decay:** `1e-6`
- **Temperature:** `0.5`
- **Projector head:** `512 -> 512 -> 128`
- **Training time:** `200 epochs`
- **k for kNN monitor:** `20`
- **Run kNN monitor every:** `5 epochs`

## Linear Probing Settings
Use the following fixed settings:
- **Optimizer:** Adam
- **Learning rate:** `1e-3`
- **Weight decay:** `1e-6`
- **Batch size:** same as SSL training
- **Training time:** `100 epochs`
- **Training data:** full training set

## Batch Size Guidance by VRAM
Allowed batch size depends on available VRAM. Suggested starting points:

- **64** for low-end graphics cards
- **128** or **256** for mid-range cards
- **512** or **1024** for better cards

---

# Experiments and Analysis

## Notes
- The **top two items are required**
- The rest are **optional**

## Required Experiments

### 1. Baseline SSL Model
Start with the baseline model and report:
- learning curves:
  - loss
  - kNN monitor accuracy
- final linear probing results

### 2. Supervised Learning Baseline
Train a model with **supervised learning (SL)** from scratch:
- use the same backbone
- remove the projector
- attach a classification head:
  - `512 -> 10`

Then compare:
- the test accuracy of the supervised model
- the test accuracy of the SSL model from linear probing

Discuss:
- how they differ

## Optional Experiments

### 3. Random Frozen Backbone Lower Bound
Use a real lower-bound baseline:
- randomly initialize the backbone
- freeze its weights permanently
- do linear probing

Compare this baseline with:
- SSL
- SL

### 4. Ablation Study for SSL
The following factors are especially important for SSL:

#### a. Types and strengths of augmentation
Study how augmentation design affects learning.

#### b. Temperature
Try different temperatures, such as:
- high temperature: `5`
- low temperature: `0.1`

Observe:
- loss curve
- kNN monitor accuracy curve

Discuss:
- whether changes in the two curves are consistent

#### c. Batch size
Start from the largest batch size that your hardware can support, such as:
- `512`

Then progressively reduce it, for example:
- `256`
- `128`
- `64`
- `32`

Observe:
- differences in the learning curves

### 5. No Projector Head
Try removing the projector head and compute the contrastive loss directly on:
- encoder outputs
- dimension `512`

Observe:
- the eventual performance

### 6. Use Projector Outputs as Representation
Try using projector head outputs as representations during evaluation:
- dimension `128`

Observe:
- the eventual performance

### 7. Transfer to a Different Dataset
An important property of a foundation model is how well its representation works on new datasets.

Do the following:
- freeze the backbone
- perform linear probing on a different dataset

Compare results using:
- SSL model
- SL model
- baseline model

Possible datasets:
- CIFAR-100
- STL-10
- Flowers-102
- Food-101
- the dataset you created in Project #1

For this part:
- resize inputs to **32x32**
- normalize input images

## Fair Comparison Rule
For meaningful comparison, the linear probing settings must be the same for all experiments, including experiments involving other datasets.

---

# Discussion

## Important Note
Do not just let AI generate the discussion section. You need to put your own thoughts into the observations and determine whether you truly understand them.

## Discussion Prompts
Discuss the following:
- Are the results and observed behaviors what you expected?
- What factors affect the results, including dataset characteristics?
- What experiments would you do if you had more time?
- What did you learn from the experiments?
- What questions still remain?

---

# Submission

Submit:
- a **report in PDF format**
- maximum **10 pages**
- **single-spaced**

## Required Report Sections
Your report should contain:

1. A brief statement of your research question and motivation in plain text
2. Description of the methods used
   - provide references for public libraries, open-source code, and/or AI tools used
3. Description of your experiments
   - include evaluation results and examples
4. A discussion section
5. List of references
6. Program code as an appendix
   - this does **not** count toward the 10-page limit
   - start the appendix from a separate page
   - code should be well organized
   - code should contain comments that help readers understand it

## Additional Report Notes
- Submit your report through **E3**
- Late submissions are accepted for up to **5 days**
- Penalty: **10% deduction per day**
- Make sure your **student ID** appears:
  - in the filename
  - on the first page
- In the methods section:
  - assume the reader reads this part **without** looking at the code appendix
  - do **not** write the report as program documentation
- Experimental results should include:
  - sufficient description
  - summarization
  - discussion

When presenting results, always ask:
- "What message do I want my reader to learn from these numbers?"

Then express that message clearly in text.

## Presentation Rules
- Use **formatted tables** in the report
- Do **not** use screenshots for tables
- Use charts or plots when appropriate

## Legibility
Legibility is very important:
- use at least **12 pt** font for main text
- use at least **10 pt** font in tables and figures

Do **not** try to cram too much material into the 10-page limit by using smaller fonts or tiny plots, because that will hurt your grade.