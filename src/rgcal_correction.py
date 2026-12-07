"""Score and apply conservative corrections to selected definition boundaries."""

from collections import defaultdict

from candidate_generator import valid_pair
from pos import get_pos_tags
from rgcal_boundaries import boundary_candidates


def boundary_proposals(records, links):
    """Build candidates only for occurrences with an existing definition."""
    tagged_records = [i for i, pairs in enumerate(links) if pairs]
    if not tagged_records:
        return []
    tags = get_pos_tags([records[i]["tokens"] for i in tagged_records])
    if tags is None:
        return []
    return [
        (sentence, index, proposed, features)
        for sentence, pos in zip(tagged_records, tags, strict=True)
        for index, pair in enumerate(links[sentence])
        for proposed, features in boundary_candidates(records[sentence]["tokens"], pair, pos)
    ]


def score_boundaries(proposals, pipeline):
    if not proposals:
        return []
    return pipeline.predict_proba([features for _, _, _, features in proposals])[:, 1].tolist()


def span_positions(pair):
    return {index for start, end in pair for index in range(start, end)}


def select_boundaries(records, labels, links, proposals, scores, cutoff):
    """Extend at most one boundary per link, keeping every other endpoint reserved."""
    updated = [list(sentence) for sentence in links]
    changes = [[] for _ in records]
    if not proposals:
        return updated, changes

    by_sentence = defaultdict(list)
    for (sentence, index, pair, _), score in zip(proposals, scores, strict=True):
        if score > cutoff:
            by_sentence[sentence].append((score, index, pair))
    for sentence, candidates in by_sentence.items():
        original = links[sentence]
        tokens = records[sentence]["tokens"]
        occupied = {position for pair in original for position in span_positions(pair)}
        occupied.update(i for i, tag in enumerate(labels[sentence]) if tag == "B-AC")
        changed = set()
        for score, index, pair in sorted(candidates, key=lambda row: (-row[0], row[2])):
            old_pair = original[index]
            old_start, old_end = old_pair[1]
            new_start, new_end = pair[1]
            if (index in changed or pair[0] != old_pair[0] or pair == old_pair
                    or not new_start <= old_start < old_end <= new_end or not valid_pair(tokens, pair)):
                continue
            added = span_positions(pair) - span_positions(old_pair)
            if occupied.intersection(added):
                continue
            changed.add(index)
            occupied.update(added)
            updated[sentence][index] = pair
            changes[sentence].append({"before": old_pair, "after": pair, "probability": score})
    return updated, changes


def correct_boundaries(records, labels, links, model):
    proposals = boundary_proposals(records, links)
    scores = score_boundaries(proposals, model["pipeline"])
    return select_boundaries(records, labels, links, proposals, scores, model["threshold"])
