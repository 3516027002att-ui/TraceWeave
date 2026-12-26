"""Apply the same external memory floor to the previously used Hungarian solver."""
import guard
import sys
if __name__ == "__main__":
    assert __debug__ and sys.argv[1:]==["judge"]
    guard.JOBS["judge"]=(570,1800)
    guard.main()
