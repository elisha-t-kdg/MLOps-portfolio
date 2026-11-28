## Model evaluation

### Evaluation approach

After experimenting with different hyperparameters and random seeds, the final model configuration was selected based on its performance on the validation dataset. The test dataset was reserved for the final evaluation of the selected model.

The final evaluation was performed using the test dataset, which contains 556 images across the five flower categories. The model was evaluated using accuracy, precision, recall, F1-score and a confusion matrix.

### Final test results

| Metric            | Result |
|-------------------|-------:|
| Test accuracy     | 89.03% |
| Macro F1-score    |  0.888 |
| Weighted F1-score |  0.891 |

### Performance per class

| Flower class | Precision | Recall | F1-score |
|--------------|----------:|-------:|---------:|
| Daisy        |     0.895 |  0.885 |    0.890 |
| Dandelion    |     0.955 |  0.934 |    0.944 |
| Roses        |     0.833 |  0.825 |    0.829 |
| Sunflowers   |     0.925 |  0.934 |    0.930 |
| Tulips       |     0.832 |  0.860 |    0.846 |

The model achieved an overall test accuracy of approximately 89%. Dandelions and sunflowers were classified particularly well, while roses and tulips were somewhat more challenging for the model.

The confusion matrix indicates that roses and tulips were occasionally confused with one another.