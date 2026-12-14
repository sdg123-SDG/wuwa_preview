"""Class-preserving refinement initialization for ASRF."""

import torch


@torch.no_grad()
def initialize_class_refinement(asb, classes):
    # Around uniform probabilities, log(p) has slope K. Preserve class order at
    # initialization; every parameter remains trainable, including residual paths.
    for encoder, residuals, output in asb.stages:
        encoder.weight[:classes].zero_()
        encoder.bias[:classes].zero_()
        output.weight.zero_()
        output.bias.zero_()
        for c in range(classes):
            encoder.weight[c, c, 0] = 1
            output.weight[c, c, 0] = classes
        for block in residuals:
            block.project.weight.zero_()
            block.project.bias.zero_()
