import argparse
from rag.retriever import get_retriever

# Small, manually annotated retrieval for smoke testing
CASES = [
    ("What is the purpose of health surveillance?", {"hse_surveillance_overview"}),
    ("When is health surveillance required for exposure to noise or vibration?", {"hse_surveillance_need"}),
    ("How can an employer assess work related stress?", {"hse_stress_risk"}),
    ("Who can a worker talk to about stress?", {"hse_stress_support"}),
    ("How can early reporting help monitor musculoskeletal symptoms?", {"hse_msd_monitoring"}),
    ("What causes occupational back pain in physically demanding jobs?", {"hse_back_pain"}),
    ("Which controls reduce workplace exposure to respiratory sensitisers?", {"hse_asthma_controls"}),
    ("How is work aggravated asthma different from occupational asthma?", {"hse_asthma_definition"}),
    ("How can employers support a phased return after sickness absence?", {"hse_return_work", "acas_return_meeting"}),
    ("How should a private return to work meeting be conducted?", {"acas_return_meeting"}),
    ("Who should keep confidential clinical notes and test results?", {"hse_records"}),
    ("When might a referral to occupational health help a worker?", {"acas_oh"}),
]


def evaluate(backend):
    retriever = get_retriever(backend)
    top1 = top3 = 0
    for query, acceptable in CASES:
        hits = retriever.search(query, k=3)
        ids = [x["id"] for x in hits]
        top1 += bool(ids and ids[0] in acceptable)
        matched = bool(acceptable.intersection(ids))
        top3 += matched
        print(f"{'PASS' if matched else 'MISS'}: {query} -> {ids}")
    print(f"Hit@1: {top1}/{len(CASES)}; Hit@3: {top3}/{len(CASES)}")
    if backend == "lexical":
        assert retriever.search("qzxwvplm") == []
        assert top3 == len(CASES), "Retrieval smoke test missed expected guidance"
    return top1, top3


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["lexical", "semantic"], default="lexical")
    evaluate(parser.parse_args().backend)
