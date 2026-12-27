"""The review of each round: how many suggestions a person accepted as they were.

A round is one learning (the number of the version that wrote the suggestions). Every label a person made
from a suggestion one by one keeps where it came from (``model``; "none of these" too, with several classes
per image), so for each round the labels are either *accepted* (``confirmed``: the class was kept) or
*corrected* (another class was chosen). The fraction
accepted without edit is ``accepted / (accepted + corrected)``. A batch accept (``accepted_batch``) and a
rejection are not one-by-one answers and are not counted. The numbers are counts, never a score of the
model, and they never decide anything.
"""

from collections import Counter
from collections.abc import Iterable

from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.embeddings.ranking import strategy_of

CONFIRMED = "confirmed"
CORRECTED = "corrected"


def round_stats(origins: Iterable[tuple[str, JsonObject]]) -> list[JsonObject]:
    """Count, per round, the suggestions accepted as they were and the ones corrected.

    Args:
        origins: ``(source, origin)`` of each label made from a suggestion (``Labels.reviewed_origins``);
            ``source`` is ``confirmed`` or ``corrected`` and ``origin`` has the ``model`` that suggested.

    Returns:
        One item per round, oldest first: ``{model, accepted, corrected, reviewed, fraction, strategy}``;
        ``fraction`` is ``accepted / reviewed`` (a round with no answer is not listed) and ``strategy`` is
        the one the order of that round used (``explore`` or ``refine``).
    """
    accepted: Counter[int] = Counter()
    corrected: Counter[int] = Counter()
    for source, origin in origins:
        model = origin.get("model")
        if not isinstance(model, int):
            continue
        if source == CONFIRMED:
            accepted[model] += 1
        elif source == CORRECTED:
            corrected[model] += 1
    rounds: list[JsonObject] = []
    for model in sorted(set(accepted) | set(corrected)):
        reviewed = accepted[model] + corrected[model]
        rounds.append(
            {
                "model": model,
                "accepted": accepted[model],
                "corrected": corrected[model],
                "reviewed": reviewed,
                "fraction": accepted[model] / reviewed,
                "strategy": strategy_of(model),
            }
        )
    return rounds
