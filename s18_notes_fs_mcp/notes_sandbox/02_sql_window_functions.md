# SQL Window Functions
Window functions perform calculations across rows related to the current row without collapsing output.
ROW_NUMBER() assigns a unique sequential integer to each row inside a partition.
RANK() leaves gaps after ties, whereas DENSE_RANK() assigns consecutive ranks.
OVER (PARTITION BY dept ORDER BY salary DESC) defines the grouping and ordering frame.
CTEs paired with window functions simplify top-N per group analytics queries.
