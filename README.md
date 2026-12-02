# Decision Model Explorer

Browser-based decision model explorer

[[App]](https://prinwinter.github.io/decision-model-explorer/)

Give it a context, a question and some options.

It runs [Decision-2.0-Kai-0.6B](https://huggingface.co/vllm-sr/Decision-2.0-Kai-0.6B) on your own device with ONNX Runtime Web.

![Input → decision model → output](docs/screenshots/explorer.png)

## How does the model decide?

The model decides in five steps:

1. **Prompt.** The context, question and options are
   combined into a single prompt ending with `Decision:`:

   ```text
   Context: ...
   Question: ...
   Options:
     ...
     ...
     ...
   Decision:
   ```

2. **Backbone.** A fine-tuned transformer with the Qwen3-0.6B architecture (28 layers, hidden size 1024) reads the prompt. Its language-modeling head, which would predict the next token, has been removed; the decision head in step 4 takes its place.

3. **Vectors.** The backbone produces one final hidden state, a 1024-dimensional vector, per input token. For $K$ options, $K + 1$ of these vectors are selected for scoring:
   - $h_i$: the final hidden state at the last token of option $i$, a representation of that option in context.
   - $q$: the final hidden state at the last token of the prompt (the end of `Decision:`), the decision query.

4. **Scores.** The decision head compares each $h_i$ with the same $q$ and gives one number, the score (logit) $z_i$:

   ```math
   z_i = \underbrace{\frac{\big(W_k\,\mathrm{LN}_h(h_i)\big) \cdot \big(W_q\,\mathrm{LN}_q(q)\big)}{\sqrt{256}}}_{\text{match}} + \underbrace{w^\top \mathrm{GELU}\big(W_c\,\mathrm{LN}_h(h_i) + W_m\,\mathrm{LN}_q(q) + b\big)}_{\text{fit}}
   ```

   - $\mathrm{LN}_h$ and $\mathrm{LN}_q$ are two layer normalizations, each with its own learned parameters, that put $h_i$ and $q$ on the same scale.
   - **Match** asks whether the option points the same way as the situation. $W_k$ and $W_q$ are learned linear projections that turn each into 256 features, and the dot product adds up how much they agree feature by feature, like query–key matching in attention. It is simple and stable, but it can only reward agreement, one feature at a time.
   - **Fit** asks whether the option suits the situation once the two are read together. $W_c$ and $W_m$ are learned linear projections whose sum goes through a GELU, and $w$ turns the result into one number, making a small MLP with one hidden layer. Because of the nonlinearity, it can catch what a dot product can't: combinations ("only when both A and B"), exceptions ("looks similar, but wrong here"), or a baseline boost for some kinds of option.
   - The two are added because scores are logits: adding them combines two pieces of evidence, the way a total score adds a written test and an interview. Match gives the base score and fit corrects it. Training decides how much each one counts.

5. **Probabilities.** A softmax turns the $K$ scores into probabilities that sum to 1, so a higher score means a higher probability:

   ```math
   p_i = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}
   ```

   ![One final hidden state per token from the backbone; h_i is taken at the last token of each option, q at the last token of the prompt; the decision head scores each h_i against q to give z_i, and a softmax turns the scores into probabilities p_i](docs/hidden-states.svg)

## Credits

App code is MIT-licensed. The model is [vllm-sr/Decision-2.0-Kai-0.6B](https://huggingface.co/vllm-sr/Decision-2.0-Kai-0.6B), used in its [ONNX conversion by onnx-community](https://huggingface.co/onnx-community/Decision-2.0-Kai-0.6B-ONNX); both are Apache-2.0.
