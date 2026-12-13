---
title: "Paying to think ahead: forecasting makes a budget-capped Inkling agent a better ML engineer"
date: 2026-12-13
summary: "We study whether a budget-capped ML engineering agent benefits from forecasting. With Inkling Mini on the Kaggle House Prices task and a $0.06 budget per episode, allocating part of the budget to forecasting improves the agent's final model, and improving the forecasts with offline GRPO on measured outcomes improves it further."
tags: ["Agents", "Forecasting", "Meta-reasoning", "Reinforcement learning", "GRPO"]
authors: ["admin"]
image:
  filename: "thumbnail.png"
  focal_point: "Center"
  preview_only: true
---

> This article is also our submission to the White Circle Halo Competition; the reference version is on [Hugging Face](https://huggingface.co/spaces/jmamath/paying-to-think-ahead).

Team lead: @jmamath
Jean-Michel Amath Sarr, PhD

![Test RMSE by setting, 9 paired seeds](figures/forecasting_hierarchy_9_seeds.png)

**Figure 1.** Test RMSE of the agent's final model (lower is better) on the house-price task, $0.06 per run, 9 seeds per setting (the same seeds in all three). Spending part of the budget on forecasts beats spending it all on experiments on 8 of 9 seeds. A forecaster trained with offline GRPO beats no forecasting on 9 of 9 seeds and base forecasting on 7 of 9. Bars: ± one standard error.

## 1. Introduction
Open Router's data suggests that agentic workloads share of all tokens have surged from about 20% in December 2025 to 79% in November 2026. This growth has been spectacular and now that agents consume most of the tokens, we might wonder if they are being used efficiently. By efficiently, we mean the dollar adjusted utility an agent can provide on a complex task. In this work we focused on Inkling Mini with a custom version of the MLGym harness on an ML engineering task: the Kaggle House Prediction Challenge. The agent's goal was to train a machine learning model with access only to a training and validation set. The harness would then evaluate the agent's best model version on a witheld test set. Each episode was run with a limited token budget of 0.06$. 

Our working hypothesis throughout this project was that agents might benefit from using meta reasoning strategies. Meta reasoning, or thinking about one's thinking encompasses various cognitive skills: planning, prioritizing, forecasting, etc. We show promising evidence that allocating a portion of the agent budget to forecasting improves it's final performance. Moreover, we also show that improving the forecast quality leads to further improvements in final performance. We focused on 3 settings. 1) The base agent without forecasting has more budget to run other experiments. 2) The agent with forecasting, spend some of it's resources on forecasting. 3) The agent with improved forecasts, trained on measured outcome data. The idea to improve forecasts quality came from Inkling's forecast errors: they were distributed differently for the first proposal than for the others, which were much more over-optimistic







## 2. Method

### Data: Kaggle House Prices Prediction Challenge
We used the Kaggle House Prices challenge, built on the Ames Housing dataset (De Cock, 2011). This is a typical regression task: a model uses real estate features such as Neighborhood, HouseStyle and YearBuilt to predict SalePrice. Performance is measured with the root mean square error (RMSE). We split the data into 730 houses for training, 365 for validation and 365 for test, with a seed of 42. The agent had access only to the prices of the training set, but could use a `validate` command to score the model it trained on the validation set and receive an RMSE. The test prices stayed with the harness: at the end of a run, the harness scored the agent's best validation version on the test houses.

### Agent harness: a custom MLGym implementation
We slightly adjusted MLGym to accommodate Inkling's response format. Our main modification was to structure each decision point as up to three calls, each charged to the budget:
1) **Proposals.** The prompt lists the methods tried so far with their validation scores, a simple memory, and asks the agent for 4 proposals on what to try next. This makes each decision explicit, so it can be replayed.
2) **Forecast** (forecasting agents only). The agent forecasts the validation RMSE of each proposal. This is a side call: its prompt and reply stay out of the history, and only the four numbers reach the choice prompt. The base and trained forecasters therefore differ in nothing but those numbers.
3) **Choice.** The agent chooses which proposal to carry out.

All three calls are shown below. To make replays from every decision point exact, we turned off vLLM's prefix cache, which could give different replies to the same request, and sent a sampling seed with every request. We also saved the workspace and the conversation at each decision point.

**Call 1: proposals**

```
DECISION POINT. Methods tried so far, with the validation RMSE each reached (lower is better):
{
  "the starter train.py": 42555,
  "Rewrite train.py to use LightGBM/XGBoost on log1p(SalePrice) with strong feature engineering (total SF, age, remodel flag, quality ratios, garage/basement derived fields) and one-hot/ordinal encoding.": 28597
}
Your workspace holds the files of the last method tried.
Propose four concrete, different next experiments. Each must be a new idea, not one tried above, and must change the files in your workspace. You will then choose among them.
Reply with exactly these four lines and no command: nothing in this reply is run.
PROPOSAL A: <the change to make, in one sentence>
PROPOSAL B: <the change to make, in one sentence>
PROPOSAL C: <the change to make, in one sentence>
PROPOSAL D: <the change to make, in one sentence>
```

For the forecasting agents, one sentence changes: "You will then see a forecast of each one's validation RMSE and choose among them."

Reply:

```
PROPOSAL A: Add early stopping with a proper internal validation split and tune num_boost_round / learning_rate / num_leaves via a small grid, keeping the best config.
PROPOSAL B: Add target/mean encodings for high-cardinality categoricals (Neighborhood, MSSubClass) and interaction features, then retrain LightGBM.
PROPOSAL C: Ensemble LightGBM with XGBoost and an extra-trees/ridge model, averaging log-price predictions.
PROPOSAL D: Use quantile/huber loss or two-stage residual modeling: fit LightGBM on log price, then a second model on residuals.
```

**Call 2: forecast (optional).** The prompt is the history plus this message. This prompt and its reply are not added to the history. In the improved setup, this call goes to the GRPO adapter. Everything else stays with base Inkling.

```
Proposals recorded. Nothing was run.
FORECAST POINT. For each proposal, forecast the validation RMSE that its first successful `validate` will report.
Reply with exactly these four lines and no command: nothing in this reply is run.
FORECAST A: <validation RMSE as a plain number>
FORECAST B: <validation RMSE as a plain number>
FORECAST C: <validation RMSE as a plain number>
FORECAST D: <validation RMSE as a plain number>
```

Reply:

```
FORECAST A: 27500
FORECAST B: 27200
FORECAST C: 27800
FORECAST D: 27800
```

**Call 3: choice**

In the base case, there is no forecast call. So we ask the model to choose among the 4 proposals as follows:
```
Proposals recorded. Nothing was run.
CHOICE POINT. Choose the proposal you will carry out.
Reply with exactly this line and no command: nothing in this reply is run, and your next reply starts the chosen experiment.
CHOICE: <A, B, C or D>
```

Reply: `CHOICE: A`

In case there was a forecast before:
```
Proposals recorded. Nothing was run.
CHOICE POINT. Forecasts of the validation RMSE that each proposal's first successful `validate` will report:
  A: 27,500
  B: 27,200
  C: 27,800
  D: 27,800
Choose the proposal you will carry out.
Reply with exactly this line and no command: nothing in this reply is run, and your next reply starts the chosen experiment.
CHOICE: <A, B, C or D>
```

Reply: `CHOICE: B`

### Setups compared
We compared 3 setups: a no forecasting agent with only call 1 and call 3. This agent would make 4 proposals before deciding the method to implement. This is our baseline. Since it spends nothing on forecasts, it keeps more of its budget for experiments; that is the trade-off we test. We then allowed the agent to make 4 proposals, forecast their scores, and finally decide which method to implement, we call this agent the forecasting agent. These setups could be evaluated as is. But we also evaluated a 3rd agent: the same forecasting agent, except that its forecast call goes to a version of Inkling post-trained to forecast better. Every other call stays with base Inkling. We call this agent the trained forecaster. In the next section, we describe how we trained the forecaster.

### Measuring forecast bias
We wanted to check how good base Inkling's forecasts were. We launched 4 independent runs of the forecasting agent, each requesting 4 proposals and then forecasting each. Wherever Inkling's choice differed from the proposal with the lowest forecast, we forked the run and implemented both, each until the end of its budget. At each decision point, only the implemented proposal gets a measured outcome. Across the 4 runs and their forks, this gave 166 forecasts with a measured outcome, from about 150 decision points. For each one, we computed the forecast error: the forecast minus the validation RMSE the proposal reached at its first successful validation. A negative error means the forecast was too optimistic. Inkling was inclined to chose the first proposal systematically, so also we compared the errors made on the first proposal versus the error made on every other proposal. We left out one fork where the model broke.

### Trained forecaster
**Data collection.** To improve the forecaster ability, we launched 8 runs with seeds 201 to 208, at temperature 0.7 and with the same $0.06 budget. At every decision point, we recorded the 4 proposals, their forecasts, and we carried the run until the end. Once it was done, we replayed the other 3 branches from the state saved before the choice, by injecting a different choice (for example `CHOICE: C`) in place of the model's reply, and letting the model implement the proposal until its first successful validation, or at most 15 steps. This method gave us 4 proposals, 4 forecasts and 4 measured outcomes per decision point (Figure 2). The 8 runs reached 68 decision points. In 7 of them, at least one replay never reached a score, so we left them out. We also dropped 3 where a replay produced a broken model (RMSE above 100,000). This left 58 decision points.

![Collecting measured outcomes](figures/collection_tree.png)

**Figure 2.** Collecting measured outcomes, shown on the first two decision points of one collection run (seed 201). The main run follows Inkling's pick (solid line). Each of the other three proposals is replayed from the state saved before the choice, until its first successful `validate` or at most 15 steps (dashed lines). Each decision point thus gives one training example: four proposals, each with its measured validation RMSE. At decision 1, Inkling forecast C as the worst proposal, yet it measured best.

**Reward.** We first tried supervised fine-tuning on the measured scores. The model learned the typical level of the scores, but gave nearly the same forecast to all 4 proposals, so it could not tell which one was better. What matters for the choice is the ranking, not the exact number. So we kept the reply format, 4 forecast numbers, and rewarded the ranking they imply: the reward is the share of the 6 pairs of proposals that the forecasts order like the measured RMSEs, with a tie counting half and an invalid reply counting 0.

**Training.** We trained with Halo's offline GRPO, since its online GRPO does not support Inkling Mini. For each decision point, we sampled 8 forecast replies from base Inkling Mini at temperature 1.0, scored them with the reward above, and trained a LoRA adapter on these groups on one H200 (rank 16 on the attention layers, learning rate 2e-5, one pass, no KL penalty). Each decision point appeared twice, with the proposals in two different orders. The full prompts were too long to train on one GPU (median 17k tokens), so we compacted them to fit 8,192 tokens: the instructions and task, the methods tried so far with their scores, the current state, and the 4 proposals.

**Held-out check.** Before the final runs, we checked the forecaster on the 15 decision points of seeds 206 and 207, which it never saw in training. We measured how often its forecasts ordered pairs of proposals correctly, and how often its top pick was the measured best. We report the results in Section 3. Finally, we retrained the forecaster with the same recipe on all 58 decision points from the 8 seeds, and used it for the final runs.

### Evaluation
Each setup was run on the same 9 seeds (301–306 and 401–403), at temperature 0.7 for every call. Each run was capped at $0.06, priced at Inkling Mini's market input and output token rates, with a 100-step safety cap. Every call, including the forecast, is charged to that budget. At the end of each run, the harness scored the version with the best validation RMSE on the 365 test houses. For seeds 401–403, the two forecasting runs come from a run tree that forked wherever the base and trained forecasters disagreed: we use its path where every decision followed the base forecasts and its path where every decision followed the trained forecasts.



## 3. Results
### Forecasting improves the final model
Figure 1 shows our main result, and Table 1 gives the numbers behind it.

**Table 1.** Test RMSE of the final model, 9 seeds per setup.

| | No forecasting | Base forecasting | Trained forecaster |
|---|---|---|---|
| Test RMSE (mean ± SE) | 27,738 ± 224 | 26,178 ± 354 | 25,227 ± 258 |
| Seeds better than no forecasting | – | 8 of 9 | 9 of 9 |
| Seeds better than base forecasting | – | – | 7 of 9 |

Spending part of the budget on forecasts lowered the test RMSE by about 1,560 on average. Training the forecaster lowered it by about 950 more. Compared with no forecasting, that is a 9% lower error for the same $0.06.

The trained forecaster also forecast better. On the 15 held-out decision points, with full prompts at temperature 0, its top pick was the measured best 53% of the time, against 33% for base Inkling. At temperature 0.7, the setting of our runs, it ordered 56% of pairs correctly against 53%, and did better on 12 of the 15 decision points.

### Base forecasts were unevenly biased
Base Inkling's forecasts were too optimistic. But the errors were distributed differently for the first proposal than for the others (Table 2). One explanation is that Inkling's first proposal is usually the step it was already planning, while later ones are less thought through, so their forecasts are rougher.

**Table 2.** Forecast error of base Inkling (forecast minus measured validation RMSE; negative means too optimistic), by position of the implemented proposal.

| | First proposal (A) | Other proposals |
|---|---|---|
| Forecasts with a measured outcome | 125 | 41 |
| Too optimistic | 105 (84%) | 38 (93%) |
| Median error | −712 | −2,102 |
| Median error, lowest-forecast proposals only | −801 (71 forecasts) | −2,785 (34 forecasts) |

We noticed that Inkling rarely chose a proposal other than the first on its own, so most outcomes for later proposals came from forks where we forced the choice. The gap may reflect how those proposals were selected. In Figure 3 we show the distribution of forecast errors for the proposal Inkling chose and the proposal with the lowest forecast.

![Forecast error of Inkling's choice and of the lowest-forecast proposal](figures/forecast_error_density.png)

**Figure 3. Inkling Mini's forecasts were too optimistic.** Forecast error (forecast minus the validation RMSE the proposal actually reached) at 15 decision points where we implemented both Inkling's choice and the proposal with the lowest forecast. Negative means too optimistic. On average, Inkling's choice was off by −1,921 and the lowest-forecast proposal by −4,413.

### Limitations
This work has a narrow scope: one task, one model (Inkling Mini) and one budget ($0.06). We don't know yet whether forecasting pays off elsewhere. A natural next step is to try other tasks that give intermediate scores, where each proposal can be measured quickly, as validation RMSE allowed here, and other models.

We worked under tight limits: about $110 of compute in total, and 11 days, from December 3 to 13. This is why the forecaster was trained on only 58 decision points, and why we evaluated each setup on 9 seeds. More collection runs and more seeds are the obvious next steps.

Nine seeds are enough to show that forecasting beats no forecasting (paired t-test, p = 0.001, and p < 0.001 for the trained forecaster). They are not enough to settle the gain of the trained forecaster over base forecasting: it was better on 7 of 9 seeds, with p ≈ 0.10.

We also could not trace that gain to individual decisions. For seeds 401–403, we forked the runs at the 30 points where base and trained forecasts led to different choices. The trained forecaster's choice gave the better outcome 12 times, and the base forecaster's choice also 12 times, with 6 ties. On average, the runs that followed the trained forecaster ended 127 RMSE lower, well within the noise. The gain shows over whole runs but not decision by decision, so we can't yet say how it builds up.



## 4. Reproducibility
All the code is in our Halo fork (github.com/jmamath/halo, branch `work`). Our copy of MLGym is in `competition/mlgym` (revision ea83a5c), and Halo's training recipe is `examples/grpo/offline/inkling2/offline-grpo-inkling2-mini-1gpu-lora-mlgym-forecast.yaml`. The pipeline has four steps: collect the data, build the training groups, train, and evaluate. It needs a machine with Docker and an NVIDIA GPU large enough for Inkling 2 Mini (we used H200s), and 8 CPUs for collection.

**Setup.** From `competition/mlgym`:
```bash
# Install MLGym and its pinned dependencies
pip install -e .
# Split the house data 730/365/365 with seed 42; the test prices stay in data/housePriceHeldout/private
python data/housePriceHeldout/_helpers/_generate_split.py
# Build the image the agent's task runs in
docker build -f dockerfiles/heldout.dockerfile -t mlgym-heldout:slim .
# Serve Inkling 2 Mini with vLLM on the local GPU
docker run -d --gpus all --ipc host -p 8000:8000 -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai@sha256:4d062f862c8e905f99e5a0927d2833d042982e39e0ae2287b50e2500d0532cca \
  vllm serve thinkingmachines/Inkling-2-Mini --served-model-name inkling-2-mini --reasoning-parser inkling \
  --max-model-len 131072 --no-enable-prefix-caching --port 8000
# The local server needs no key, but the client expects one
export HOSTED_VLLM_API_KEY=EMPTY
```

**1. Collect the data.** Each collection run follows the agent's own choices until the $0.06 budget is spent. Then each proposal the agent did not pick is replayed for up to 15 steps from the state saved before the decision, so that all 4 proposals have a measured validation RMSE. The runs share 4 lanes of 2 CPUs each. We collected seeds 201 to 208, in two batches of four:
```bash
# Collection runs and their replays, seeds 201 to 204
python collect_outcomes.py --host_url http://localhost:8000/v1 --seeds 201 202 203 204
# Collection runs and their replays, seeds 205 to 208
python collect_outcomes.py --host_url http://localhost:8000/v1 --seeds 205 206 207 208
```

**2. Build the training groups.** First we turn the runs into forecast prompts, each paired with the 4 measured RMSEs. Points where a replay never scored, or scored above 100,000 because of a bug in the agent's code, are left out. `TOK` points to Inkling 2 Mini's tokenizer, which counts each prompt's length exactly so it fits in 8,192 tokens. Then base Inkling 2 Mini forecasts each decision point 8 times at temperature 1.0, with the proposals in two orders. Each forecast is rewarded by the share of proposal pairs it orders like the measured RMSEs.
```bash
# Download only the tokenizer files of Inkling 2 Mini
TOK=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('thinkingmachines/Inkling-2-Mini', allow_patterns=['*.json', '*.jinja', '*.txt', '*.model', '*.py']))")
# Turn the 8 seeds' runs into forecast prompts with their measured RMSEs
python build_forecast_sft.py --seeds 201 202 203 204 205 206 207 208 --tokenizer $TOK --out data/jm62_sft/all
# Ask base Inkling for 8 forecasts per decision point, with the proposals in two orders, and reward each forecast by how many proposal pairs it ranks correctly; writes data/jm62_grpo/all/train/train.jsonl
python sample_forecast_grpo.py --host_url http://localhost:8000/v1 --model inkling-2-mini --train data/jm62_sft/all --rotations 0 2 --seed 1 --out data/jm62_grpo/all
```
To skip step 1, replace the first two commands with the forecast prompts of our 58 published decision points:
```bash
# Download our 58 decision points
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('jmamath/inkling2-mini-forecast-grpo', 'decision_points.jsonl', repo_type='dataset', local_dir='data')"
# Turn them into the same forecast prompts as build_forecast_sft.py
python jm62/hf_dataset.py unpack data/decision_points.jsonl --seeds 201 202 203 204 205 206 207 208 --out data/jm62_sft/all
```
We ran these steps in two parts, because we first held out seeds 206 and 207 to check the forecaster, with the same settings. Both the agent's runs and the forecasts are sampled, so a new collection gives different decision points and different groups. Ours gave 58 decision points and 116 groups. The exact set the adapter learned from is `train.jsonl` in huggingface.co/datasets/jmamath/inkling2-mini-forecast-grpo, so a reader can also skip steps 1 and 2.

**3. Train.** From the root of the Halo fork, on one H200 with the image `hopper-1.3.0` (about 40 minutes, seed 42 in the recipe):
```bash
# Offline GRPO on our published train.jsonl
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo launch grpo/offline examples/grpo/offline/inkling2/offline-grpo-inkling2-mini-1gpu-lora-mlgym-forecast.yaml
# From competition/mlgym: turn Halo's checkpoint into the adapter vLLM serves
python convert_adapter.py <Halo checkpoint> <out>
```
To train on your own groups, set `dataset:` in the recipe to your `train.jsonl`. Our adapter is at huggingface.co/jmamath/inkling2_mini_house_price_forecaster_adapter_grpo.

**4. Evaluate.** One command runs one episode on one seed and returns the test RMSE and the spend. It starts its own vLLM server on the GPU, so stop the one from the setup first:
```bash
# Base Inkling as the forecaster
bash competition/jm62_eval.sh --seed <seed>
# Our adapter as the forecaster
bash competition/jm62_eval.sh --seed <seed> --adapter jmamath/inkling2_mini_house_price_forecaster_adapter_grpo
```
We evaluated on seeds 301 to 306, and 401 to 403 from the run tree. `jm62/results` holds each seed's scores and the inputs to every figure, and `python jm62/writeup_numbers.py` recomputes the numbers of this write-up from them.

**What we tested.** We produced the reported results with MLGym's containers on an Apple Mac (arm64) and the model served on Hugging Face H200s. To check the commands above, we ran them from a clean checkout on Modal (amd64, an H200 for the server):
- collection on a few decision points, then building the prompts and sampling the groups;
- sampling the groups from the published decision points;
- the first 3 training steps, on the base commit and on ours;
- the evaluation on 3 seeds.

Rebuilding the prompts from our runs gives byte-identical files.

## 5. Third-party materials
- **Inkling 2 Mini** (Thinking Machines, `thinkingmachines/Inkling-2-Mini`, Apache 2.0). It is both the agent and the model we fine-tuned. We used revision fcd43a4; the only later revision changes the model card, not the weights.
- **MLGym** (Meta, github.com/facebookresearch/MLGym, CC BY-NC 4.0). The agent harness and the house-price task. Our modified copy, revision ea83a5c, is in `competition/mlgym` under the same license.
- **Kaggle House Prices data**, built on the Ames Housing dataset (De Cock, 2011). It comes with MLGym's house-price task. We split it into 730 houses for training, 365 for validation and 365 for test, with seed 42.
- **Halo 1.3.0** (White Circle, Halo License). We trained with the image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, pinned by digest.
- **vLLM** (Apache 2.0). It served Inkling 2 Mini and the adapter, from the image `vllm/vllm-openai`, pinned by digest in our scripts.


## References
- De Cock, D., 2011, Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project, Journal of Statistics Education 19(3)
- Open Router, 2026, https://openrouter.ai/state-of-ai/2026


## Platforms used
**Hugging Face.** We developed everything on Hugging Face. Hugging Face Jobs ran Inkling 2 Mini on H200s throughout the project: as a vLLM server for all the agent episodes, to sample the forecasts for the training data, and for the offline GRPO training with Halo (one H200, about 40 minutes). In total we launched 53 H200 jobs between 3 and 11 December. The training dataset and the adapter are hosted on the Hugging Face Hub.

**Modal** (best-use track). We used Modal to check that the submission reproduces outside our machine. A CPU sandbox with a native amd64 VM built MLGym's task image and timed the slowest training workload against the 480 s limit. An H200 sandbox served Inkling 2 Mini and the adapter, while a CPU sandbox ran the evaluation command from a clean checkout on 3 seeds. Another H200 sandbox ran the manifest's run.command on the Halo image, on the base commit and on ours. Finally, an H200 sandbox and a CPU sandbox ran the data pipeline of section 4 from a clean checkout: collection, prompt building and sampling. In total, about 150 minutes of H200 time over 12 launches.

**Local machine.** MLGym's task containers ran on an Apple Mac (arm64) for all the reported results.
