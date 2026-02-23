pbpaste | sed $'s/\xc2\xa0/ /g' | sed $'s/\xef\xbb\xbf//g' > clean_test.py
python clean_test.py