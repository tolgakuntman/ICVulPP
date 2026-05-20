import pandas as pd
import re



# Function to extract the first repo URL and store all hashes in a list
# def process_multiple_urls(reference_urls):
#     git_url2 = r'(?P<repo>(https|http):\/\/github\.com\/[^\/]+\/[^\/]+)\/commit\/(?P<hash>\w+)(\?[^#]*)?(#.*)?'

#     urls = reference_urls.split(';')  # Split the string by semicolons
#     repo_url = None
#     hash_codes = []

#     for i, url in enumerate(urls):
#         match = re.match(git_url2, url)
#         if match:
#             # Keep the first repo URL encountered
#             if repo_url is None:
#                 repo_url = match.group('repo').replace(r'http:', r'https:')
#             hash_codes.append(match.group('hash'))

#     # Return the first repo URL and a list of hashes
#     return pd.Series([repo_url, hash_codes])def process_multiple_urls(reference_urls):
    # handle missing / non-string inputs


def process_multiple_urls(reference_urls):
    """
    Given a semicolon-separated string of GitHub commit URLs, return a Series:
    [first_repo_url_or_None, list_of_commit_hashes].
    Handles missing / non-string inputs.
    """
    # handle missing / non-string inputs
    if not isinstance(reference_urls, str) or pd.isna(reference_urls) or reference_urls.strip() == '':
        return pd.Series([None, []])

    git_url2 = r'(?P<repo>(https|http):\/\/github\.com\/[^\/]+\/[^\/]+)\/commit\/(?P<hash>[0-9a-fA-F]+)(?:\?[^#]*)?(?:#.*)?'

    urls = reference_urls.split(';')  # Split the string by semicolons
    repo_url = None
    hash_codes = []

    for url in urls:
        url = url.strip()
        if not url:
            continue
        match = re.match(git_url2, url)
        if match:
            # Keep the first repo URL encountered
            if repo_url is None:
                repo_url = match.group('repo').replace('http:', 'https:')
            hash_codes.append(match.group('hash'))

    # Return the first repo URL and a list of hashes
    return pd.Series([repo_url, hash_codes])
