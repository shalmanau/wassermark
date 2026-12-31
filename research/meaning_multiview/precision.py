"""S144. Refuse an unusable GPU runtime before the full replay."""
from research.meaning_multiview.batched import main

if __name__=='__main__':main(check_precision=True)
