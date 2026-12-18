# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""File-system primitives: advisory-locked file access, hashing and downloads."""
import errno
import fcntl
import hashlib
import os
import subprocess
import time
import traceback

import requests

# Downstream services occasionally reject requests without a browser user agent.
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; WOW64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/53.0.2785.104 Safari/537.36 Core/1.53.2372.400 QQBrowser/9.5.10548.400"
)

DOWNLOAD_CHUNK_SIZE = 4096 * 10


class LockedFile:
    """Open a file under an advisory lock (fcntl.flock).

    Used for every read/write of shared JSON state so concurrent uvicorn
    workers never observe partially written files. Readers share a LOCK_SH
    (concurrent reads do not serialize each other); writers take LOCK_EX.
    For truncating modes the file is only truncated *after* the lock is
    held, so a failed lock can no longer wipe the file.
    """

    def __init__(self, filename, mode='a', max_retries=8, retry_delay=0.1):
        """Record how the file will be opened and locked.

        Args:
            filename: Path of the file to open under a lock.
            mode: Built-in open() mode; "r"/"rb" take a shared lock, all
                other modes take an exclusive lock, and "w"/"wb" truncate
                only after the lock is held.
            max_retries: Maximum lock acquisition attempts before giving up.
            retry_delay: Base delay in seconds between attempts, doubled
                after each failed attempt (exponential backoff).
        """
        self.filename = filename
        self.mode = mode
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.file_handle = None

    def __enter__(self):
        """Open the file and acquire the advisory lock, retrying with backoff.

        Returns:
            The locked open file handle (truncated first when the mode is
            "w"/"wb").

        Raises:
            TimeoutError: when the lock cannot be acquired within
                max_retries attempts.
            OSError: when opening or locking fails for a reason other than
                the lock being held (errno not EAGAIN/EACCES).
        """
        read_only = self.mode in ("r", "rb")
        lock_flags = (fcntl.LOCK_SH if read_only else fcntl.LOCK_EX) | fcntl.LOCK_NB
        truncate = self.mode in ("w", "wb")
        # Open truncating modes as append so the content survives until the lock is acquired.
        open_mode = ("a+b" if "b" in self.mode else "a+") if truncate else self.mode
        for attempt in range(self.max_retries):
            try:
                self.file_handle = open(self.filename, open_mode)
                fcntl.flock(self.file_handle.fileno(), lock_flags)
                if truncate:
                    self.file_handle.seek(0)
                    self.file_handle.truncate()
                return self.file_handle
            except (IOError, OSError) as e:
                if self.file_handle:
                    self.file_handle.close()
                    self.file_handle = None

                if e.errno in (errno.EAGAIN, errno.EACCES):
                    if attempt < self.max_retries - 1:
                        time.sleep(self.retry_delay * (2 ** attempt))
                        continue
                    raise TimeoutError(f"Failed to acquire file lock after {self.max_retries} attempts")
                raise

        raise TimeoutError(f"Failed to acquire file lock after {self.max_retries} attempts")

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Flush, fsync and close the file, releasing the lock.

        Args:
            exc_type: Exception type raised inside the with-block, if any.
            exc_val: Exception instance, if any.
            exc_tb: Exception traceback, if any.

        Returns:
            False, so exceptions from the with-block propagate; cleanup
            errors are printed as warnings and swallowed.
        """
        try:
            if self.file_handle:
                self.file_handle.flush()
                os.fsync(self.file_handle.fileno())
                self.file_handle.close()
                self.file_handle = None
        except Exception as e:
            print(f"Warning: Error during file cleanup: {e}")
        return False


def make_signature(md5_hexdigest: str, file_size: int) -> str:
    """The file identity used for deduplication: md5 + zero-padded size.

    Args:
        md5_hexdigest: Hex md5 digest of the file content.
        file_size: File size in bytes.

    Returns:
        The md5 hex digest concatenated with the size zero-padded to 16
        digits.
    """
    return md5_hexdigest + f"{file_size:016d}"


def signature_file(file_path) -> str:
    """Compute the deduplication signature (md5 + size) of a file on disk.

    The file is read in 64 KiB chunks under a shared advisory lock.

    Args:
        file_path: Path of the file to hash.

    Returns:
        The signature string produced by make_signature.
    """
    hasher = hashlib.md5()
    file_size = 0
    with LockedFile(file_path, "rb") as f:
        while chunk := f.read(1024 * 64):
            file_size += len(chunk)
            hasher.update(chunk)

    return make_signature(hasher.hexdigest(), file_size)


def _hash_stream_to_file(content_iter, saveto):
    """Write a chunk iterator to saveto while hashing it. Returns (signature, size).

    Args:
        content_iter: Iterable of bytes chunks to write.
        saveto: Destination file path, written under an exclusive lock.

    Returns:
        Tuple (signature, size) where signature is the md5+size deduplication
        signature and size is the total number of bytes written.
    """
    total_file_size = 0
    hasher = hashlib.md5()
    with LockedFile(saveto, "wb") as f:
        for chunk in content_iter:
            total_file_size += len(chunk)
            hasher.update(chunk)
            f.write(chunk)

    return make_signature(hasher.hexdigest(), total_file_size), total_file_size


def download_file(url, saveto, chunk_size=DOWNLOAD_CHUNK_SIZE):
    """Download a URL into saveto. Returns (signature, size) or None on failure.

    Args:
        url: HTTP(S) URL to fetch (TLS verification disabled, browser
            user-agent header sent).
        saveto: Destination file path.
        chunk_size: Streaming chunk size in bytes.

    Returns:
        Tuple (signature, size) of the downloaded file, or None when the
        response status is not 200 or an exception occurs (printed).
    """
    try:
        response = requests.get(url, stream=True, verify=False, headers={'user-agent': BROWSER_USER_AGENT})
        if response.status_code != 200:
            print(f"Download failed, {str(response.content, encoding='utf-8')}")
            return None

        return _hash_stream_to_file(response.iter_content(chunk_size=chunk_size), saveto)
    except Exception:
        traceback.print_exc()
    return None


def download_file_from_ssh(path, ip, password, saveto):
    """Copy a remote file via scp. Returns (signature, size) or None on failure.

    Args:
        path: Path of the file on the remote host.
        ip: Remote host address, optionally as "user@host".
        password: Password passed to sshpass for authentication.
        saveto: Local destination file path.

    Returns:
        Tuple (signature, size) of the copied file, or None when scp exits
        non-zero or an exception occurs (printed).
    """
    try:
        print(f"scp -o StrictHostKeyChecking=no {ip}:{path} {saveto}")
        code = subprocess.call(
            ["sshpass", "-p", password, "scp", "-o", "StrictHostKeyChecking=no", f"{ip}:{path}", saveto]
        )
        if code != 0:
            print(f"Failed to download file from ssh: {path}")
            return None

        return signature_file(saveto), os.path.getsize(saveto)
    except Exception:
        traceback.print_exc()
    return None


def extract_file_name_by_url(url):
    """Extract the file name from a URL, dropping query string and fragment.

    Args:
        url: URL to extract the file name from, or None.

    Returns:
        The last path component of the URL with any "?..." or "#..." suffix
        removed, or None when url is None.
    """
    if url is None:
        return None
    split_points = [i for i in (url.find("?"), url.find("#")) if i != -1]
    if split_points:
        url = url[:min(split_points)]

    e = url.rfind("/")
    if e != -1:
        url = url[e + 1:]
    return url


def extract_file_name_by_ssh(url):
    """Extract the file name (last path component) from an ssh/scp style path.

    Args:
        url: Remote path such as "/home/user/file.log", or None.

    Returns:
        The substring after the last "/" (the path itself when it has no
        "/"), or None when url is None.
    """
    if url is None:
        return None
    i = url.rfind("/")
    if i != -1:
        url = url[i + 1:]
    return url
