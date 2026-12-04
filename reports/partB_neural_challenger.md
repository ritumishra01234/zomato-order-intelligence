# Part B — Neural challenger

CPU PyTorch MLP: 64/32 hidden units, batch normalisation, ReLU, weighted BCE, Adam, ReduceLROnPlateau and early stopping. Validation only was used for epoch selection.

Test PR-AUC: 0.3029; ROC-AUC: 0.8030. Compare these with the selected Stage 2 model; the neural challenger is not automatically promoted.
