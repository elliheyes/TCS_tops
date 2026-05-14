def compute_betti_numbers(tops_df, pair):
    top_i = pair["top_i_fiber"]
    top_j = pair["top_j_fiber"]

    row_i = tops_df.iloc[top_i]
    row_j = tops_df.iloc[top_j]

    h12_1 = row_i["h12s"]
    h12_2 = row_j["h12s"]

    rank_K1 = row_i["rank Ks"]
    rank_K2 = row_j["rank Ks"]

    rank_N1 = pair["rank_N1"]
    rank_N2 = pair["rank_N2"]

    rank_N1N2 = pair["rank_N1N2"]
    rank_N1T2 = pair["rank_N1T2"]
    rank_N2T1 = pair["rank_N2T1"]

    b2 = rank_N1N2 + rank_K1 + rank_K2
    b3 = rank_N1N2 + rank_N1T2 + rank_N2T1 - rank_N1 - rank_N2 + 2*h12_1 + 2*h12_2 + rank_K1 + rank_K2 + 23

    return {"b2": b2, "b3": b3}