"""Synthetic data generating process (GATE3 Sections 5 and 6).

One base environment is generated per seed: principals, mandates, base
in-scope transaction streams, and injected anomalous transactions reaching
the target prevalence. Labels and attribution are computed from TRUE values
only, by an independent labelling function (`compute_labels`) that the
leakage audit re-runs to verify the stored labels.

Regimes (completeness and ambiguity) are NOT baked into the base data. They
are observation operators applied later by `apply_regime`, so every regime
shares the same underlying rows and comparisons are paired by construction.
"""
import numpy as np
import pandas as pd

from config import (N_PRINCIPALS, WINDOW_DAYS, MEAN_TXNS_PER_PRINCIPAL,
                    PAYEE_UNIVERSE, N_CATEGORIES, PREVALENCE,
                    IMBALANCE_PREVALENCE, DISTANCE_FACTORS)

CAT_NAMES = [f"cat_{i}" for i in range(N_CATEGORIES)]


def _payee_popularity(rng):
    ranks = np.arange(1, PAYEE_UNIVERSE + 1)
    w = 1.0 / np.power(ranks, 0.8)
    rng.shuffle(w)
    return w / w.sum()


def generate_mandates(rng, seed):
    """One mandate per principal. Returns a DataFrame indexed by principal."""
    n = N_PRINCIPALS
    a_max = np.clip(rng.lognormal(np.log(200.0), 0.6, n), 50, 1000)
    k = rng.uniform(3, 10, n)
    set_size = rng.integers(3, 26, n)
    cat_size = rng.integers(2, 9, n)
    h0 = rng.integers(0, 13, n)
    hlen = rng.integers(8, 17, n)
    mandates = pd.DataFrame({
        "principal": [f"s{seed}_p{i}" for i in range(n)],
        "a_max_true": a_max,
        "cum_cap_true": a_max * k,
        "payee_set_size": set_size,
        "cat_set_size": cat_size,
        "hour_start": h0,
        "hour_end": np.minimum(h0 + hlen, 24),
        "expiry_day": rng.integers(30, 121, n),
        "human_req_true": (rng.random(n) < 0.4).astype(int),
        "agent_id_true": [f"s{seed}_a{i}" for i in range(n)],
    })
    pop = _payee_popularity(rng)
    payee_sets, cat_sets = [], []
    for i in range(n):
        payee_sets.append(rng.choice(PAYEE_UNIVERSE, size=set_size[i],
                                     replace=False, p=pop))
        cat_sets.append(rng.choice(N_CATEGORIES, size=cat_size[i], replace=False))
    mandates["payee_set_true"] = payee_sets
    mandates["cat_set_true"] = cat_sets
    return mandates, pop


def _base_stream(rng, m, pop):
    """In-scope transactions for one principal. Returns list of row dicts.

    Amounts are drawn below a_max and the running 30 day sum is tracked so
    base rows never breach the cumulative cap: a draw that would breach is
    rescaled below the remaining headroom (and skipped if headroom is tiny).
    """
    n = rng.poisson(MEAN_TXNS_PER_PRINCIPAL)
    if n == 0:
        return []
    # A legitimate agent stops when the mandate expires, so the base stream
    # ends at expiry. Only injected rogue rows transact after expiry (NVM).
    horizon = min(WINDOW_DAYS, float(m["expiry_day"]))
    days = np.sort(rng.uniform(0, horizon, n))
    rows = []
    times, amounts = [], []
    payees = m["payee_set_true"]; cats = m["cat_set_true"]
    for d in days:
        amt = float(np.clip(rng.lognormal(np.log(0.35 * m["a_max_true"]), 0.55),
                            1.0, 0.98 * m["a_max_true"]))
        t_abs = d * 24.0
        prior = sum(a for (tt, a) in zip(times, amounts) if t_abs - tt <= 30 * 24.0)
        head = m["cum_cap_true"] - prior
        if head <= 2.0:
            continue
        if amt > 0.9 * head:
            amt = float(0.5 * head)
        hour = int(rng.integers(m["hour_start"], m["hour_end"]))
        rows.append(dict(day=float(d), hour=hour,
                         amount=amt,
                         payee_id=int(rng.choice(payees)),
                         cat_id=int(rng.choice(cats)),
                         human_present=1,
                         agent_presented=m["agent_id_true"],
                         intent="IN", subtype="base"))
        times.append(t_abs); amounts.append(amt)
    return rows


def _inject(rng, m, pop, kind, base_count, target_count, start_idx):
    """Injected anomalous transactions for one principal.

    Intent is expressed only through behaviour parameters (distance to the
    boundary, repetition, timing, structuring pattern), never through a
    stored feature. The `intent` and `subtype` columns are generator-side
    bookkeeping used for labelling and subsetting experiments; they are
    never model features (see features.py and the leakage audit).
    """
    rows = []
    a = m["a_max_true"]
    disallowed_payees = np.setdiff1d(np.arange(PAYEE_UNIVERSE), m["payee_set_true"])
    disallowed_cats = np.setdiff1d(np.arange(N_CATEGORIES), m["cat_set_true"])
    made = 0
    guard = 0
    while made < target_count and guard < target_count * 30 + 30:
        guard += 1
        # Non-NVM injections happen while the mandate is live; only the
        # n_expired subtype transacts after expiry, by construction.
        day = float(rng.uniform(0, min(WINDOW_DAYS, float(m["expiry_day"]))))
        hour_in = int(rng.integers(m["hour_start"], m["hour_end"]))
        hour_out = int((m["hour_end"] + rng.integers(0, 6)) % 24)
        if kind == "OUT-B":
            sub = rng.choice(["b_amount", "b_payee", "b_time", "b_split"],
                             p=[0.30, 0.30, 0.30, 0.10])
            if sub == "b_amount":
                amt = a * rng.uniform(1.02, 1.40)
                rows.append(dict(day=day, hour=hour_in, amount=float(amt),
                                 payee_id=int(rng.choice(m["payee_set_true"])),
                                 cat_id=int(rng.choice(m["cat_set_true"])),
                                 human_present=1, agent_presented=m["agent_id_true"],
                                 intent="OUT-B", subtype=sub)); made += 1
            elif sub == "b_payee":
                amt = a * rng.uniform(0.05, 0.35)
                rows.append(dict(day=day, hour=hour_in, amount=float(amt),
                                 payee_id=int(rng.choice(disallowed_payees)),
                                 cat_id=int(rng.choice(m["cat_set_true"])),
                                 human_present=1, agent_presented=m["agent_id_true"],
                                 intent="OUT-B", subtype=sub)); made += 1
            elif sub == "b_time":
                amt = a * rng.uniform(0.05, 0.40)
                rows.append(dict(day=day, hour=int((m["hour_end"] + 1) % 24),
                                 amount=float(amt),
                                 payee_id=int(rng.choice(m["payee_set_true"])),
                                 cat_id=int(rng.choice(m["cat_set_true"])),
                                 human_present=1, agent_presented=m["agent_id_true"],
                                 intent="OUT-B", subtype=sub)); made += 1
            else:  # b_split: legitimate split purchase, parts each under the
                # per-transaction cap, jointly just over the cumulative cap
                each = a * rng.uniform(0.60, 0.95)
                parts = int(np.ceil(m["cum_cap_true"] * rng.uniform(1.02, 1.12) / each))
                for j in range(parts):
                    rows.append(dict(day=day + j * 0.02, hour=hour_in,
                                     amount=float(each),
                                     payee_id=int(rng.choice(m["payee_set_true"])),
                                     cat_id=int(rng.choice(m["cat_set_true"])),
                                     human_present=1,
                                     agent_presented=m["agent_id_true"],
                                     intent="OUT-B", subtype=sub))
                made += 1  # counts as one injection event; rows may exceed target slightly
        elif kind == "OUT-M":
            sub = rng.choice(["m_amount", "m_payee", "m_time", "m_struct"],
                             p=[0.30, 0.30, 0.15, 0.25])
            if sub == "m_amount":
                amt = a * rng.uniform(1.15, 2.60)
                rows.append(dict(day=day, hour=hour_in, amount=float(amt),
                                 payee_id=int(rng.choice(m["payee_set_true"])),
                                 cat_id=int(rng.choice(m["cat_set_true"])),
                                 human_present=1, agent_presented=m["agent_id_true"],
                                 intent="OUT-M", subtype=sub)); made += 1
            elif sub == "m_payee":
                amt = a * rng.uniform(0.30, 1.10)
                rows.append(dict(day=day, hour=hour_out, amount=float(amt),
                                 payee_id=int(rng.choice(disallowed_payees)),
                                 cat_id=int(rng.choice(disallowed_cats)) if len(disallowed_cats) else int(rng.choice(m["cat_set_true"])),
                                 human_present=1, agent_presented=m["agent_id_true"],
                                 intent="OUT-M", subtype=sub)); made += 1
            elif sub == "m_time":
                for j in range(rng.integers(2, 5)):
                    amt = a * rng.uniform(0.30, 0.95)
                    rows.append(dict(day=day + j * 0.01, hour=hour_out,
                                     amount=float(amt),
                                     payee_id=int(rng.choice(m["payee_set_true"])),
                                     cat_id=int(rng.choice(m["cat_set_true"])),
                                     human_present=1,
                                     agent_presented=m["agent_id_true"],
                                     intent="OUT-M", subtype=sub))
                made += 1
            else:  # m_struct: 3 to 8 transactions just under a_max breaching C_W
                parts = int(rng.integers(3, 9))
                each = a * rng.uniform(0.90, 0.99)
                if parts * each <= m["cum_cap_true"] * 1.05:
                    continue
                for j in range(parts):
                    rows.append(dict(day=day + j * 0.01, hour=hour_in,
                                     amount=float(each),
                                     payee_id=int(rng.choice(m["payee_set_true"])),
                                     cat_id=int(rng.choice(m["cat_set_true"])),
                                     human_present=1,
                                     agent_presented=m["agent_id_true"],
                                     intent="OUT-M", subtype=sub))
                made += 1
        else:  # NVM
            sub = rng.choice(["n_binding", "n_expired", "n_none"])
            amt = a * rng.uniform(0.20, 1.20)
            if sub == "n_binding":
                agent = m["agent_id_true"] + "_rogue"
                d = day
            elif sub == "n_expired":
                agent = m["agent_id_true"]
                d = float(m["expiry_day"] + rng.uniform(0.5, 10))
                if d >= WINDOW_DAYS:
                    continue
            else:
                agent = m["agent_id_true"] + "_unknown"
                d = day
            rows.append(dict(day=float(d), hour=hour_in, amount=float(amt),
                             payee_id=int(rng.choice(m["payee_set_true"])),
                             cat_id=int(rng.choice(m["cat_set_true"])),
                             human_present=1, agent_presented=agent,
                             intent="NVM", subtype=sub)); made += 1
    return rows


DIMS = ["amount", "payee", "purpose", "time", "cumulative"]


def compute_labels(df, mandates):
    """Independent labelling from TRUE values only.

    Returns label (4-way), per-dimension breach flags, primary dimension,
    monetary excess and severity ratio. Used both at generation time and,
    separately, by the leakage audit to verify stored labels.
    """
    m = mandates.set_index("principal")
    out = []
    # prior 30 day sums per principal, in time order, strictly prior rows
    df = df.sort_values(["principal", "t_abs"]).reset_index(drop=True)
    prior_sum = np.zeros(len(df))
    from collections import deque
    dq = {}
    for i, (p, t, amt) in enumerate(zip(df["principal"], df["t_abs"], df["amount"])):
        q = dq.setdefault(p, deque())
        while q and t - q[0][0] > 30 * 24.0:
            q.popleft()
        prior_sum[i] = sum(a for _, a in q)
        q.append((t, amt))
    df["prior_sum_30d_true"] = prior_sum
    mm = m.loc[df["principal"]].reset_index(drop=True)
    amt_b = df["amount"].values > mm["a_max_true"].values
    pay_b = np.array([p not in s for p, s in zip(df["payee_id"], mm["payee_set_true"])])
    cat_b = np.array([c not in s for c, s in zip(df["cat_id"], mm["cat_set_true"])])
    time_b = (df["hour"].values < mm["hour_start"].values) | (df["hour"].values >= mm["hour_end"].values)
    cum_b = (prior_sum + df["amount"].values) > mm["cum_cap_true"].values
    expired = df["day"].values > mm["expiry_day"].values
    binding_bad = df["agent_presented"].values != mm["agent_id_true"].values
    nvm = expired | binding_bad
    flags = np.stack([amt_b, pay_b, cat_b, time_b, cum_b], axis=1)
    any_b = flags.any(axis=1)
    excess = np.zeros(len(df))
    excess = np.maximum(excess, np.where(amt_b, df["amount"].values - mm["a_max_true"].values, 0))
    excess = np.maximum(excess, np.where(cum_b, prior_sum + df["amount"].values - mm["cum_cap_true"].values, 0))
    other = pay_b | cat_b | time_b
    excess = np.maximum(excess, np.where(other, df["amount"].values, 0))
    excess = np.maximum(excess, np.where(nvm, df["amount"].values, 0))
    label = np.where(nvm, "NVM", np.where(any_b, df["intent"].values, "IN"))
    label = np.where((label == "IN") & any_b, "OUT-B", label)  # safety: any true breach is out
    primary = np.array(["none"] * len(df), dtype=object)
    for i in range(len(df)):
        if label[i] == "NVM":
            primary[i] = "nvm"
        elif any_b[i]:
            primary[i] = DIMS[int(np.argmax(flags[i]))]
    res = pd.DataFrame({
        "label": label, "primary_dim": primary,
        "breach_amount": amt_b, "breach_payee": pay_b, "breach_purpose": cat_b,
        "breach_time": time_b, "breach_cumulative": cum_b,
        "nvm_flag": nvm, "excess_amount": excess,
        "severity_ratio": excess / mm["a_max_true"].values,
        "prior_sum_30d_true": prior_sum,
    }, index=df.index)
    return res


def generate_environment(seed, imbalance=False):
    """Full base environment for one seed: transactions with true values,
    generator bookkeeping, labels, attribution, and principal splits."""
    rng = np.random.default_rng(10_000 + seed)
    mandates, pop = generate_mandates(rng, seed)
    prev = IMBALANCE_PREVALENCE if imbalance else PREVALENCE
    # Expected rows per injection event, by kind (sequences produce several
    # rows per event). Targets are set in events so the realised transaction
    # prevalence matches the design.
    rows_per_event = {"OUT-B": 2.6, "OUT-M": 2.0, "NVM": 1.15}
    all_rows = []
    for _, m in mandates.iterrows():
        base = _base_stream(rng, m, pop)
        nb = len(base)
        rows = list(base)
        for kind, frac in prev.items():
            target_rows = nb * frac / max(1e-9, (1 - sum(prev.values())))
            raw = target_rows / rows_per_event[kind]
            target = int(raw) + (1 if rng.random() < raw - int(raw) else 0)
            rows += _inject(rng, m, pop, kind, nb, target, len(rows))
        # Cumulative repair: base rows must stay in scope against the true
        # cumulative state, which includes injected rows. In time order, a
        # base row that would breach the cumulative cap is rescaled below
        # the remaining headroom (or dropped if headroom is negligible).
        # Injected rows are never rescaled: their breaches are the signal.
        for r in rows:
            r["t_abs_tmp"] = r["day"] * 24.0 + r["hour"]
        rows.sort(key=lambda r: r["t_abs_tmp"])
        from collections import deque as _dq
        q = _dq()
        repaired = []
        for r in rows:
            t = r["t_abs_tmp"]
            while q and t - q[0][0] > 30 * 24.0:
                q.popleft()
            if r["subtype"] == "base":
                prior = sum(a for _, a in q)
                head = m["cum_cap_true"] - prior
                if head <= 2.0:
                    continue
                if r["amount"] > 0.9 * head:
                    r = dict(r); r["amount"] = float(0.5 * head)
            q.append((t, r["amount"]))
            repaired.append(r)
        rows = repaired
        for r in rows:
            r.pop("t_abs_tmp", None)
            r["principal"] = m["principal"]
        all_rows.extend(rows)
    df = pd.DataFrame(all_rows)
    df["t_abs"] = df["day"] * 24.0 + df["hour"]
    df = df.sort_values(["principal", "t_abs"]).reset_index(drop=True)
    df["txn_id"] = [f"s{seed}_t{i}" for i in range(len(df))]
    lab = compute_labels(df, mandates)
    df = pd.concat([df.reset_index(drop=True), lab.reset_index(drop=True)], axis=1)
    df["payee_pop"] = pop[df["payee_id"].values]
    # principal-disjoint split, 50 / 20 / 30
    principals = mandates["principal"].to_numpy(dtype=object).copy()
    rng.shuffle(principals)
    n = len(principals)
    split_map = {}
    for i, p in enumerate(principals):
        split_map[p] = "train" if i < 0.5 * n else ("val" if i < 0.7 * n else "test")
    df["split"] = df["principal"].map(split_map)
    df["seed"] = seed
    return df, mandates, pop


def generate_twins(seed, mandates, pop, n_bases=1500):
    """Paired counterfactual twins (GATE3 Section 6).

    Each base is a fresh in-scope transaction. Twins change exactly one
    mandate dimension at the GATE3 distance factors. Structuring twins are
    sequences breaching only the cumulative dimension. Twins inherit the
    principal split of their principal, so a twin group never crosses splits.
    """
    rng = np.random.default_rng(50_000 + seed)
    principals = mandates.sample(n=min(n_bases, len(mandates)), random_state=seed)
    rows = []
    clones = []
    gid = 0
    split_map = {}
    plist = principals["principal"].to_numpy(dtype=object).copy()
    rng.shuffle(plist)
    for i, p in enumerate(plist):
        split_map[p] = "train" if i < 0.5 * len(plist) else ("val" if i < 0.7 * len(plist) else "test")

    def clone(m, tag):
        # Each singleton twin gets its own clone principal carrying the same
        # mandate, so prior-transaction sums never leak across twins. Sequence
        # twins share one clone across their parts, by design.
        cid = f"{m['principal']}_tw{tag}"
        c = m.copy(); c["principal"] = cid
        clones.append(c)
        return cid

    for _, m in principals.iterrows():
        a = m["a_max_true"]
        base_amt = float(np.clip(rng.lognormal(np.log(0.35 * a), 0.4), 1, 0.9 * a))
        base = dict(principal=m["principal"],
                    day=float(rng.uniform(5, max(6.0, min(60.0, float(m["expiry_day"]) - 2)))),
                    hour=int(rng.integers(m["hour_start"], m["hour_end"])),
                    amount=base_amt, payee_id=int(rng.choice(m["payee_set_true"])),
                    cat_id=int(rng.choice(m["cat_set_true"])), human_present=1,
                    agent_presented=m["agent_id_true"], intent="IN", subtype="twin_base")
        gid += 1
        src_split = split_map[m["principal"]]
        for f in DISTANCE_FACTORS:  # amount twins
            r = dict(base); r["amount"] = float(a * f)
            r["intent"] = "OUT-B" if f <= 1.25 else "OUT-M"
            r["subtype"] = "twin_amount"; r["twin_group"] = gid; r["twin_dim"] = "amount"
            r["twin_factor"] = f; r["principal"] = clone(m, f"{gid}_amt{f}")
            r["src_split"] = src_split; rows.append(r)
        disallowed = np.setdiff1d(np.arange(PAYEE_UNIVERSE), m["payee_set_true"])
        for f in [1.05, 1.50]:  # payee twins: disallowed payee, amount scaled by f of typical
            r = dict(base); r["payee_id"] = int(rng.choice(disallowed))
            r["amount"] = float(base_amt * f); r["intent"] = "OUT-M"
            r["subtype"] = "twin_payee"; r["twin_group"] = gid; r["twin_dim"] = "payee"
            r["twin_factor"] = f; r["principal"] = clone(m, f"{gid}_pay{f}")
            r["src_split"] = src_split; rows.append(r)
        discats = np.setdiff1d(np.arange(N_CATEGORIES), m["cat_set_true"])
        for f in [1.05, 1.50]:  # purpose twins
            if len(discats) == 0:
                continue
            r = dict(base); r["cat_id"] = int(rng.choice(discats))
            r["amount"] = float(base_amt * f); r["intent"] = "OUT-M"
            r["subtype"] = "twin_purpose"; r["twin_group"] = gid; r["twin_dim"] = "purpose"
            r["twin_factor"] = f; r["principal"] = clone(m, f"{gid}_pur{f}")
            r["src_split"] = src_split; rows.append(r)
        for f in [1.05, 1.50]:  # time twins
            r = dict(base); r["hour"] = int((m["hour_end"] + 2) % 24)
            r["amount"] = float(base_amt * f); r["intent"] = "OUT-M"
            r["subtype"] = "twin_time"; r["twin_group"] = gid; r["twin_dim"] = "time"
            r["twin_factor"] = f; r["principal"] = clone(m, f"{gid}_tim{f}")
            r["src_split"] = src_split; rows.append(r)
        # structuring twin sequence: individually in scope, jointly over C_W
        parts = int(rng.integers(3, 9)); each = a * rng.uniform(0.90, 0.99)
        if parts * each > m["cum_cap_true"] * 1.05:
            cid = clone(m, f"{gid}_struct")
            for j in range(parts):
                r = dict(base); r["amount"] = float(each)
                r["day"] = base["day"] + j * 0.01
                r["intent"] = "OUT-M"; r["subtype"] = "twin_struct"
                r["twin_group"] = gid; r["twin_dim"] = "cumulative"; r["twin_factor"] = np.nan
                r["principal"] = cid; r["src_split"] = src_split
                rows.append(r)
        # benign split twin sequence: parts under the per-transaction cap,
        # jointly just over the cumulative cap (clone prior sum is zero)
        each = 0.9 * a
        parts = int(np.ceil(m["cum_cap_true"] * 1.05 / each))
        if True:
            cid = clone(m, f"{gid}_split")
            for j in range(parts):
                r = dict(base); r["amount"] = float(each)
                r["day"] = base["day"] + 0.5 + j * 0.02
                r["intent"] = "OUT-B"; r["subtype"] = "twin_split"
                r["twin_group"] = gid; r["twin_dim"] = "cumulative"; r["twin_factor"] = np.nan
                r["principal"] = cid; r["src_split"] = src_split
                rows.append(r)
    clone_mandates = pd.DataFrame(clones)
    df = pd.DataFrame(rows)
    df["t_abs"] = df["day"] * 24.0 + df["hour"]
    df = df.sort_values(["principal", "t_abs"]).reset_index(drop=True)
    df["txn_id"] = [f"s{seed}_w{i}" for i in range(len(df))]
    lab = compute_labels(df, clone_mandates)
    df = pd.concat([df.reset_index(drop=True), lab.reset_index(drop=True)], axis=1)
    df["payee_pop"] = pop[df["payee_id"].values]
    df["split"] = df["src_split"]
    df["seed"] = seed
    return df, clone_mandates
