"""Use the original memory guard and add the recovery entry point."""
import guard
import sys
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['recover']
    guard.JOBS['recover']=(880,10800)
    guard.main()
