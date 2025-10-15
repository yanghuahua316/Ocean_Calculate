"""Asynchronous IO operations - Reduce IO wait time"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class AsyncWriter:
    """Asynchronous file writer - Reduces IO wait time"""

    def __init__(self, max_workers: int = 2):
        """Initialize asynchronous writer

        Args:
            max_workers: Maximum number of worker threads
        """
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.futures = []

    def write_file(
        self,
        filepath: Path,
        content: str,
        mode: str = 'w'
    ):
        """Asynchronously write to file

        Args:
            filepath: File path
            content: File content
            mode: Write mode
        """
        future = self.executor.submit(
            self._write_to_file, filepath, content, mode
        )
        self.futures.append(future)
        return future

    def _write_to_file(
        self,
        filepath: Path,
        content: str,
        mode: str
    ) -> bool:
        """Actual file write operation

        Args:
            filepath: File path
            content: File content
            mode: Write mode

        Returns:
            Whether operation was successful
        """
        try:
            filepath = Path(filepath)
            filepath.parent.mkdir(parents=True, exist_ok=True)

            with open(filepath, mode, encoding='utf-8') as f:
                f.write(content)
                f.flush()

            return True

        except Exception as e:
            logger.error(f"Failed to write file {filepath}: {e}")
            return False

    def write_csv_row(
        self,
        filepath: Path,
        row_data: list,
        headers: Optional[list] = None
    ):
        """Asynchronously write CSV row

        Args:
            filepath: CSV file path
            row_data: Row data list
            headers: Table headers (for new files)
        """
        future = self.executor.submit(
            self._write_csv_row, filepath, row_data, headers
        )
        self.futures.append(future)
        return future

    def _write_csv_row(
        self,
        filepath: Path,
        row_data: list,
        headers: Optional[list]
    ) -> bool:
        """Actual CSV row write operation

        Args:
            filepath: CSV file path
            row_data: Row data
            headers: Table headers

        Returns:
            Whether operation was successful
        """
        try:
            filepath = Path(filepath)
            filepath.parent.mkdir(parents=True, exist_ok=True)

            file_exists = filepath.exists()
            mode = 'a' if file_exists else 'w'

            with open(filepath, mode, encoding='utf-8') as f:
                # Write headers first if new file and headers provided
                if not file_exists and headers:
                    f.write(','.join(str(h) for h in headers) + '\n')

                # Write data row
                row_str = ','.join(str(item) for item in row_data) + '\n'
                f.write(row_str)
                f.flush()

            return True

        except Exception as e:
            logger.error(f"Failed to write CSV row to {filepath}: {e}")
            return False

    def wait_all(self, timeout: Optional[float] = None) -> tuple[int, int]:
        """Wait for all write operations to complete

        Args:
            timeout: Timeout in seconds

        Returns:
            (completed count, not completed count)
        """
        if not self.futures:
            return 0, 0

        completed = []
        not_completed = []

        for future in as_completed(self.futures, timeout=timeout):
            try:
                future.result()
                completed.append(future)
            except Exception as e:
                logger.error(f"Write operation failed: {e}")
                not_completed.append(future)

        # Clean up completed futures
        self.futures = not_completed

        return len(completed), len(not_completed)

    def shutdown(self, wait: bool = True):
        """Shutdown executor

        Args:
            wait: Whether to wait for all tasks to complete
        """
        if wait:
            self.wait_all()

        self.executor.shutdown(wait=wait)


def read_file(filepath: Path, encoding: str = 'utf-8') -> str:
    """Read file content

    Args:
        filepath: File path
        encoding: File encoding

    Returns:
        File content

    Raises:
        FileNotFoundError: File does not exist
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    with open(filepath, 'r', encoding=encoding) as f:
        return f.read()


def ensure_dir(dirpath: Path):
    """Ensure directory exists

    Args:
        dirpath: Directory path
    """
    dirpath = Path(dirpath)
    dirpath.mkdir(parents=True, exist_ok=True)
