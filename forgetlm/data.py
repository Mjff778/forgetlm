import numpy as np
import hashlib

def load_users(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()

    users = {}
    text = text.split("\n\n")

    for speech in text:
        lines = speech.partition("\n") #Split each speech into lines
        speaker = lines[0]
        speaker = speaker.strip() 

        if not speaker.endswith(":") or lines[2] == "": # Check if the speaker name ends with a colon and if speaker has content in the speech
            continue  # Skip this speech if the speaker name is not valid or if the speech is empty 

        speaker = speaker.strip(":")  # Remove the colon from the speaker name
        if speaker not in users:
            users[speaker] = ""
        users[speaker] += speech + "\n\n"  # Append the speech to the user speeches

    return users


def build_vocab(text):
    chars = set()
    for char in text: # Iterate through each character in the text
        chars.add(char)

    chars = sorted(chars) # Sort the characters in ascending order

    stoi = {}
    for i in range(len(chars)):
        stoi[chars[i]] = i # Create a mapping from character to index

    return chars, stoi

def encode(text, stoi):
    array = []
    for char in text: # Iterate through each character in the text
        array.append(stoi[char])
    result = np.array(array, dtype=np.int64) # Convert the array to a numpy array of type int64
    return result


def decode(ids, chars):
    text = []
    for id in ids: # Iterate through each index in the ids array
        text.append(chars[id]) # Append the character corresponding to the index to the text
    return "".join(text) # Join the list of characters into a single string


def hash_to_int(text):
    hash_object = hashlib.sha256(text.encode()) # Create a SHA-256 hash object from the text
    hex_dig = hash_object.hexdigest() # Get the hexadecimal representation of the hash
    return int(hex_dig, 16) # Convert the hexadecimal string to an integer


def is_val(name):
    text = "val|" + name # Create a string with the prefix "val|" and the name
    return hash_to_int(text) % 10 == 0 # Return True if the hash of the text modulo 10 is equal to 0


def split_users(users):
    train = {}
    val = {}

    for name, text in users.items(): # Iterate through each user and their corresponding text
        if is_val(name): # Check if the user should be in the validation set
            val[name] = text
        else:
            train[name] = text

    return dict(sorted(train.items())), dict(sorted(val.items()))


def join_users(users):
    users = dict(sorted(users.items())) # Sort the users dictionary by keys
    return "".join(users.values())


def load_ids(path="data/input.txt"):
    with open(path, encoding="utf-8") as f:
        text = f.read()

    chars, stoi = build_vocab(text) # Build the vocabulary and character-to-index mapping
    users = load_users(path) # Load the users and their corresponding speeches
    train_ids, val_ids = split_users(users) # Split the users into training and validation sets
    return chars, stoi, encode(join_users(train_ids), stoi), encode(join_users(val_ids), stoi) # Return the characters, character-to-index mapping, encoded training data, and encoded validation data