import os, sys, time
while not os.path.exists(sys.argv[1]):
    time.sleep(30)
time.sleep(5)
