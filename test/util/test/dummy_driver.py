import argparse
from sipyco.pc_rpc import simple_server_loop

class DriverTest:
    def __init__(self, simulation: bool = False):
        # simulation flag should come from a test parameter to be able to run test on real device also
        self.simulation = simulation

    def ping(self):
        print(f"{'Simulation' if self.simulation else 'Non simulation'} version of do_something method.")

    def close(self):
        pass

    def __enter__(self, *args, **kwargs):
        return self
    
    def __exit__(self, *args, **kwargs):
        pass
    
def main():
    parser = argparse.ArgumentParser(description="Run the simple server loop with specified host and port.")
    parser.add_argument('--host', type=str, default='::1', help='Host address to run the server on.')
    parser.add_argument('--port', type=int, default=4000, help='Port number to run the server on.')
    
    args = parser.parse_args()
    
    with DriverTest() as driver:
        simple_server_loop({"driver_test": driver}, args.host, args.port)
        
if __name__ == "__main__":
    main()