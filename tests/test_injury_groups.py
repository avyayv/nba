from nba.algorithms.injury_groups import classify


def test_named_structure_does_not_imply_tear_or_identify_an_unrelated_procedure():
    assert classify("Left Achilles; Soreness")[3] == "Achilles other mention"
    assert classify("Left Knee; Surgery")[3] == ""
    assert classify("Right knee; ACL sprain")[3] == "ACL other mention"
    assert classify("Left ACL; Repair")[3] == "ACL tear or operation"
    assert classify("Right Third Metatarsal Head; Stress Reaction")[:2] == (
        "foot/toes",
        "bone stress",
    )
