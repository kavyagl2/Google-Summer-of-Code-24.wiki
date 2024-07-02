# Week of Preprocessing and setting the Data right

## Overview

This week, I've made significant progress in implementing a Graph Isomorphism Network (GIN) with transformers for the DBPedia NABU system. The goal is to replace the current GAT (Graph Attention Network) encoder with a GIN, while maintaining the transformer decoder. Here's a detailed breakdown of the work done so far.

Certainly! Here's a concise markdown section for code access:

## Code Access

The complete implementation of the Graph Isomorphism Network (GIN) with Transformers for the DBpedia NABU system can be found in the following Colab notebook:

[GIN Implementation Notebook](https://github.com/kavyagl2/Google-Summer-of-Code-24/blob/5cd61db3a480979bb63e2d1a6e9fa8bbac36b8d7/GIN.ipynb)

This notebook contains all the code snippets discussed in this update, including:
- Environment setup and library imports
- Dataset loading and preprocessing
- T5 model initialization
- GIN model implementation
- Data pipeline setup

Feel free to review the code, run it, or suggest improvements directly on GitHub. Your feedback and contributions are welcome!

## Code Implementation

### 1. Environment Setup

We start by installing the necessary libraries:

```python
%%capture
pip install datasets torch_geometric
```

### 2. Importing Libraries

```python
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration, AdamW
from datasets import load_dataset
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torch.nn import Sequential, Linear, ReLU
from torch_geometric.nn import GINConv, global_add_pool
import json
```

These imports cover PyTorch, Transformers, datasets handling, and specific modules for GIN implementation.

### 3. Device Configuration and Model Loading

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = T5Tokenizer.from_pretrained("t5-small")
model = T5ForConditionalGeneration.from_pretrained("t5-small").to(device)
```

We're using the T5-small model as our transformer component, with GPU acceleration if available.

### 4. Dataset Loading

```python
train_url = "https://storage.googleapis.com/gresearch/kelm-corpus/updated-2021/quadruples-train.tsv"
validation_url = "https://storage.googleapis.com/gresearch/kelm-corpus/updated-2021/quadruples-validation.tsv"
test_url = "https://storage.googleapis.com/gresearch/kelm-corpus/updated-2021/quadruples-test.tsv"

train_dataset = load_dataset("csv", data_files=train_url, delimiter='\t')
validation_dataset = load_dataset("csv", data_files=validation_url, delimiter='\t')
test_dataset = load_dataset("csv", data_files=test_url, delimiter='\t')
```

We're using the KELM corpus dataset, which contains knowledge graph triples and corresponding natural language sentences.

### 5. Data Parsing and Preprocessing

We've implemented two key functions:

1. `parse_nested_json`: Parses the nested JSON structure of our dataset.
2. `preprocess_function`: Tokenizes the input data for our model.

These functions are applied to our datasets:

```python
train_dataset = train_dataset.map(parse_nested_json, batched=True, batch_size=1000)
train_dataset = train_dataset.map(preprocess_function, batched=True)
# (Similar for validation and test datasets)
```

### 6. DataLoader Creation

```python
train_dataloader = DataLoader(train_dataset, batch_size=8, shuffle=True)
validation_dataloader = DataLoader(validation_dataset, batch_size=8)
test_dataloader = DataLoader(test_dataset, batch_size=8)
```

These DataLoaders will be used to feed data into our model during training and evaluation.

### 7. GIN Model Implementation

```python
class GIN(torch.nn.Module):
    def __init__(self, num_node_features, num_classes):
        super(GIN, self).__init__()
        self.conv1 = GINConv(Sequential(Linear(num_node_features, 64), ReLU(), Linear(64, 64)))
        self.conv2 = GINConv(Sequential(Linear(64, 64), ReLU(), Linear(64, 64)))
        self.conv3 = GINConv(Sequential(Linear(64, 64), ReLU(), Linear(64, 64)))
        self.conv4 = GINConv(Sequential(Linear(64, 64), ReLU(), Linear(64, 64)))
        self.conv5 = GINConv(Sequential(Linear(64, 64), ReLU(), Linear(64, 64)))
        self.fc1 = Linear(64, 64)
        self.fc2 = Linear(64, num_classes)

    def forward(self, x, edge_index, batch):
        # Implementation of forward pass
        # ...
```

This is our implementation of the Graph Isomorphism Network. It consists of 5 GIN convolution layers followed by two fully connected layers.

## Progress Summary

1. **Dataset Preparation**: Successfully loaded and preprocessed the KELM corpus dataset.
2. **T5 Integration**: Integrated the T5-small model as our transformer component.
3. **GIN Implementation**: Implemented a Graph Isomorphism Network model.
4. **Data Pipeline**: Created a robust data pipeline with parsing, preprocessing, and DataLoader setup.

## Next Steps

1. Integrate the GIN model with the T5 transformer.
2. Implement the training loop.
3. Add evaluation metrics.
4. Fine-tune the model and optimize hyperparameters.

This week's progress lays a solid foundation for replacing the GAT encoder with GIN in the DBPedia NABU system. The next phase will focus on integrating these components and beginning the training process.