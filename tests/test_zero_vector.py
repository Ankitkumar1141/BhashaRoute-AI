from route import predict


def test_zero_weight_group_falls_back_to_bias():
    model = {
        "labels": ["a", "b"],
        "bias": [0, 1],
        "vectors": {"word": {"hello": [0, 2, 0]}},
    }
    assert predict("hello", model) == "b"
    model["vectors"]["word"]["hello"][0] = 1
    assert predict("hello", model) == "a"
