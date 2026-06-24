"""Метрики: confusion (precision/recall/F1/acc) на бинарную задачу SAME."""


def confusion(pairs, pred_fn):
    """pred_fn(pair) -> bool|None (None = воздержался). Возвращает dict метрик."""
    tp = fp = fn = tn = 0
    for p in pairs:
        v = pred_fn(p)
        if v is None:
            continue
        if v and p.same:
            tp += 1
        elif v and not p.same:
            fp += 1
        elif (not v) and p.same:
            fn += 1
        else:
            tn += 1
    n = tp + fp + fn + tn
    acc = (tp + tn) / max(n, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return dict(n=n, tp=tp, fp=fp, fn=fn, tn=tn, acc=acc, prec=prec, rec=rec, f1=f1)


def group_purity(groups, items):
    """Доля собранных групп, все члены которых — из одного GT-товара."""
    item_of = {m: it for it, ms in enumerate(items) for m in ms}
    if not groups:
        return 0.0, 0
    pure = sum(1 for g in groups if len({item_of[x] for x in g}) == 1)
    return pure / len(groups), pure
