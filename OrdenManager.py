from ib_insync import Option, LimitOrder, Order

"""
Orden manager clase encargada de mandar ordenes ejecutarlas y salirse de ellas, siempre se mandan 

"""

class  OrderManager:
    def __init_(self, ib):
        self.ib = ib
        