"""Ask a ROS node to shut down, from this process: what `rosnode kill` does.

The command is a Python of its own that first loads ROS: 0.7 s on this board
before it asks anything, measured beside a replay. That long a Point-LIO to
be restarted went on, and the pose was held while the wearer walked. With
the two seconds roslaunch then waited before it started the next
(respawn_delay, now LIO_RESPAWN_S) a restart took 4.2–4.9 s from asked for to
the first pose gone by, on every lift ride and every pose run away; 1.2 s of
it is Point-LIO starting. Asked from here and started 0.3 s on, it is 2.1 s.

And in 0.7 s the node of that name may be another. lio_watchdog.py judged
the poses a Point-LIO had said before map_frame.py restarted it, and its
`rosnode kill` found the next one: so a node is asked where it was found
(node_uri, shut_down), and one started since is at another address.
"""

import http.client
import xmlrpc.client

import rosgraph
import rospy

WAIT_S = 5.0   # a node asked to shut down is given this long to answer


class _Patient(xmlrpc.client.Transport):
    """One that does not wait for ever on a node that hangs."""

    def make_connection(self, host):
        conn = super().make_connection(host)
        conn.timeout = WAIT_S
        return conn


def node_uri(name):
    """Where the node of this name takes calls, as the master has it; None if it knows none of the name."""
    try:
        return rosgraph.Master(rospy.get_name()).lookupNode(name)
    except rosgraph.MasterException:
        return None


def shut_down(uri):
    """Ask the node at uri to shut down. One that is gone, or drops the line
    while asked, is on its way down: as rosnode has it."""
    try:
        xmlrpc.client.ServerProxy(uri, transport=_Patient()).shutdown(rospy.get_name(), "restart")
    except (OSError, xmlrpc.client.Error, http.client.HTTPException):
        pass


def kill_node(name):
    """Ask the node of this name to shut down, if there is one. Returns where it was."""
    uri = node_uri(name)
    if uri:
        shut_down(uri)
    return uri
