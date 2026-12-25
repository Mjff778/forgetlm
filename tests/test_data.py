from forgetlm.data import build_vocab, decode, encode, is_val, join_users, load_users, split_users


def test_round_trip():
    with open("data/input.txt", encoding="utf-8") as f:
        text = f.read()
    chars, stoi = build_vocab(text)

    ids = encode(text, stoi)
    result = decode(ids, chars)

    assert result == text


def test_known_codes():
    with open("data/input.txt", encoding="utf-8") as f:
        text = f.read()
    
    chars, stoi = build_vocab(text)
    ids = encode("ROMEO", stoi)
    

    assert ids.tolist() == [30, 27, 25, 17, 27]
    assert len(chars) == 65


def test_users():
    users = load_users("data/input.txt")
    assert len(users) == 299  
    assert len(users["GLOUCESTER"]) == 40359


def test_split():
    users = load_users("data/input.txt")
    train, val = split_users(users)
    
    assert len(train) == 265
    assert len(val) == 34
    assert len(join_users(train)) == 1025153