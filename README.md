# Decision Model Explorer

A decision model is a fast model that answers a question by choosing among the options you give it. 

Try one in your browser at [decision-model-explorer](https://prinwinter.github.io/decision-model-explorer/): give it a context, a question and some options.

It runs [Decision-2.0-Kai-0.6B](https://huggingface.co/vllm-sr/Decision-2.0-Kai-0.6B) ([vLLM Semantic Router](https://github.com/vllm-project/semantic-router)) on your own device with ONNX Runtime Web.

![Input → decision model → output](docs/screenshots/explorer.png)

## How does the model decide?

The model this app runs, decides in four steps:

1. **Prompt.** The context, question and options go into one prompt that ends with `Decision:`.
2. **Backbone.** A fine-tuned model with the Qwen3-0.6B architecture reads the prompt. Its text-generating head has been removed.
3. **Vectors.** The model outputs one vector (hidden state) per token, and only $K + 1$ of them are used for $K$ options:
   - $h_i$, at the last token of option $i$, represents that option, read in context: what option $i$ means given the context, the question and the options before it.
   - $q$, at the last token of the whole prompt, represents the situation at the moment of decision: what kind of option the context calls for.

   The model can't look ahead, so $h_i$ has read the prompt only up to option $i$, while $q$ has read all of it. These meanings aren't set by hand: training pushes the correct option's $h_i$ to score highest against $q$.

   ![One output vector per token; h_i is taken at the last token of each option, q at the last token of the prompt](docs/hidden-states.svg)

4. **Scores.** A small head compares each $h_i$ with the same $q$ and gives one number, the score $z_i$:

```math
z_i = \underbrace{\frac{\big(W_k\,\mathrm{LN}(h_i)\big) \cdot \big(W_q\,\mathrm{LN}(q)\big)}{\sqrt{256}}}_{\text{match}} + \underbrace{w^\top \mathrm{GELU}\big(W_c\,\mathrm{LN}(h_i) + W_m\,\mathrm{LN}(q) + b\big)}_{\text{fit}}
```

- LN (layer normalization) puts both vectors on the same scale.
- Match asks whether the option points the same way as the situation. $W_k$ and $W_q$ turn each into 256 learned features, and the dot product adds up how much they agree feature by feature, like query–key matching in attention. It is simple and stable, but it can only reward agreement, one feature at a time.
- Fit is a small neural network that reads the option and the situation together. Because of the nonlinearity (GELU), it can catch what a dot product can't: combinations ("only when both A and B"), exceptions ("looks similar, but wrong here"), or a baseline boost for some kinds of option. $w$ turns its output into one number.
- The two are added because scores are logits: adding them combines two pieces of evidence, the way a total score adds a written test and an interview. Match gives the base score and fit corrects it. Training decides how much each one counts.

A softmax then turns the scores into probabilities, so a higher score means a higher probability:

```math
p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
```

## Credits

App code is MIT-licensed. The model is [vllm-sr/Decision-2.0-Kai-0.6B](https://huggingface.co/vllm-sr/Decision-2.0-Kai-0.6B), used in its [ONNX conversion by onnx-community](https://huggingface.co/onnx-community/Decision-2.0-Kai-0.6B-ONNX); both are Apache-2.0.
