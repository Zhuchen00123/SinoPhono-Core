"""Run from the extracted folder with Python 3.10 or later."""
from sinophono_core import SiniticIMVEV4Schema


def main():
    schema = SiniticIMVEV4Schema()
    for sample in [("t͡sʰ", "ɿ", "˥˩"), ("t", "iuŋ", "35"), ("t", "iɔŋ", "35"),
                   ("t", "an", None), ("!", "an", "55")]:
        result = schema.encode_split(*sample)
        print(sample, result.status, result.slots, result.tone, result.failure_code)


if __name__ == "__main__":
    main()
