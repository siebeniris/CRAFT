from collections import defaultdict
import torch
from torch.nn import MSELoss, CosineEmbeddingLoss
from rouge_score import rouge_scorer

# Initialize English-specific scorer (for backward compatibility)
rouge_scorer_eng = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
# Initialize language-agnostic scorer (no stemming)
rouge_scorer_general = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)

mse_loss = MSELoss()
cos_loss = CosineEmbeddingLoss()
cos = torch.nn.CosineSimilarity(dim=1)


def get_rouge_scores(pred, target, lang="eng"):
    """Calculate ROUGE scores with language-specific configuration.

    Args:
        pred: List of predicted texts
        target: List of reference texts
        lang: Language code ("eng", "zh", "chi", etc.)
    """
    # Use appropriate scorer based on language
    scorer = rouge_scorer_eng if lang.lower() in ["eng", "en", "english"] else rouge_scorer_general

    metrics_test = defaultdict(list)
    for pred, target in zip(pred, target):
        scores = scorer.score(target, pred)
        for metric, score in scores.items():
            metrics_test[f"{metric}_f"].append(score.fmeasure)
    return metrics_test


def get_multi_ref_rouge_scores(preds, references_list, lang="eng"):
    """Multi-reference ROUGE: for each (pred, refs) pair, score against every
    ref and take the maximum F-measure. Standard COCO-style multi-ref ROUGE.

    Args:
        preds: List[str] of length N — one prediction per example.
        references_list: List[List[str]] — references_list[i] is the list
            of reference strings for example i.
    Returns:
        dict with keys 'rouge1_f', 'rouge2_f', 'rougeL_f', each a list
        of length N (max-over-refs F-measure per example).
    """
    scorer = rouge_scorer_eng if lang.lower() in ["eng", "en", "english"] else rouge_scorer_general
    out = defaultdict(list)
    for pred, refs in zip(preds, references_list):
        if not refs:
            for k in ("rouge1", "rouge2", "rougeL"):
                out[f"{k}_f"].append(0.0)
            continue
        best = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
        for r in refs:
            s = scorer.score(r, pred)
            for k in best:
                best[k] = max(best[k], s[k].fmeasure)
        for k in best:
            out[f"{k}_f"].append(best[k])
    return out


def normalize_multiref_for_sacrebleu(references_list):
    """Make multi-reference lists acceptable to evaluate/sacrebleu.

    SacreBLEU's corpus interface requires every prediction to have the same
    number of references. COCO is almost always 5 refs/image, but a few images
    can have 6+ or fewer. We keep all available refs and pad shorter examples
    by repeating their last reference; this avoids dropping valid captions and
    has no effect when every example already has the same ref count.
    """
    normalized = []
    max_refs = 1
    for refs in references_list:
        if isinstance(refs, str):
            refs = [refs]
        refs = [str(ref) for ref in refs if ref is not None]
        if not refs:
            refs = [""]
        normalized.append(refs)
        max_refs = max(max_refs, len(refs))

    return [
        refs + [refs[-1]] * (max_refs - len(refs))
        for refs in normalized
    ]


def pick_oracle_from_k(candidates_per_example, references_list, lang="eng"):
    """Oracle-of-K: for each example pick the candidate with the highest
    multi-ref ROUGE-L against the example's references.

    Args:
        candidates_per_example: List[List[str]] — len N, each inner list len K.
        references_list:        List[List[str]] — len N, each inner list = refs.
    Returns:
        (best_preds: List[str], best_indices: List[int])
    """
    scorer = rouge_scorer_eng if lang.lower() in ["eng", "en", "english"] else rouge_scorer_general
    best_preds, best_indices = [], []
    for cands, refs in zip(candidates_per_example, references_list):
        if not cands:
            best_preds.append("")
            best_indices.append(-1)
            continue
        if not refs:
            best_preds.append(cands[0])
            best_indices.append(0)
            continue
        best_idx, best_score = 0, -1.0
        for i, c in enumerate(cands):
            cand_best = max(scorer.score(r, c)["rougeL"].fmeasure for r in refs)
            if cand_best > best_score:
                best_score, best_idx = cand_best, i
        best_preds.append(cands[best_idx])
        best_indices.append(best_idx)
    return best_preds, best_indices


def loss_metrics(X, Y):
    X_reshape = X.view(-1, X.size(-1))
    Y_reshape = Y.view(-1, Y.size(-1))
    batch_seq_len = Y_reshape.shape[0]
    device = X.device
    target = torch.ones(batch_seq_len).to(device)

    cosloss = cos_loss(X_reshape, Y_reshape, target, reduction='mean')
    mseloss = mse_loss(X, Y, reduction='mean')  # already averaged
    return cosloss, mseloss


def eval_embeddings(X, Y):
    """
    Evaluate the embeddings cosine similarities and mse loss.
    :param X:
    :param Y:
    :return:
    """
    return cos(X, Y).mean(), mse_loss(X, Y)


def check_normalization(embeds):
    norms = torch.norm(embeds, p=2, dim=-1)  # [N]
    # Check if all norms are close to 1.0
    is_normalized = torch.allclose(norms, torch.ones_like(norms), atol=1e-6)
    return is_normalized
