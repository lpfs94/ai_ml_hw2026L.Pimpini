(define (domain sokoban-model-b)
  (:requirements :strips :typing :action-costs)
  (:types cell box direction)

  (:predicates
    (at-robot ?c - cell)
    (facing ?d - direction)
    (at-box ?b - box ?c - cell)
    (clear ?c - cell)
    (adj ?c1 - cell ?c2 - cell ?d - direction)
    (left-of ?d1 - direction ?d2 - direction)
    (right-of ?d1 - direction ?d2 - direction)
    (is-sink ?c - cell)
    (removed ?b - box)
    (is-target ?c - cell)
    (on-target ?b - box)
  )

  (:functions (total-cost))

  (:action turn-left
    :parameters (?d1 - direction ?d2 - direction)
    :precondition (and (facing ?d1) (left-of ?d1 ?d2))
    :effect (and
      (not (facing ?d1))
      (facing ?d2)
      (increase (total-cost) 1)
    )
  )

  (:action turn-right
    :parameters (?d1 - direction ?d2 - direction)
    :precondition (and (facing ?d1) (right-of ?d1 ?d2))
    :effect (and
      (not (facing ?d1))
      (facing ?d2)
      (increase (total-cost) 1)
    )
  )

  (:action move-forward
    :parameters (?from - cell ?to - cell ?d - direction)
    :precondition (and
      (at-robot ?from)
      (facing ?d)
      (adj ?from ?to ?d)
      (clear ?to)
    )
    :effect (and
      (not (at-robot ?from))
      (at-robot ?to)
      (clear ?from)
      (not (clear ?to))
      (increase (total-cost) 1)
    )
  )

  (:action push-forward
    :parameters (?r - cell ?bcell - cell ?to - cell ?b - box ?d - direction)
    :precondition (and
      (at-robot ?r)
      (facing ?d)
      (at-box ?b ?bcell)
      (adj ?r ?bcell ?d)
      (adj ?bcell ?to ?d)
      (clear ?to)
    )
    :effect (and
      (not (at-robot ?r))
      (at-robot ?bcell)
      (clear ?r)
      (not (at-box ?b ?bcell))
      (at-box ?b ?to)
      (not (clear ?to))
      (not (on-target ?b))
      (increase (total-cost) 1)
    )
  )

  (:action push-forward-to-sink
    :parameters (?r - cell ?bcell - cell ?sink - cell ?b - box ?d - direction)
    :precondition (and
      (at-robot ?r)
      (facing ?d)
      (at-box ?b ?bcell)
      (adj ?r ?bcell ?d)
      (adj ?bcell ?sink ?d)
      (clear ?sink)
      (is-sink ?sink)
    )
    :effect (and
      (not (at-robot ?r))
      (at-robot ?bcell)
      (clear ?r)
      (not (at-box ?b ?bcell))
      (not (on-target ?b))
      (removed ?b)
      (increase (total-cost) 1)
    )
  )

  (:action mark-goal
    :parameters (?b - box ?c - cell)
    :precondition (and
      (at-box ?b ?c)
      (is-target ?c)
      (not (on-target ?b))
    )
    :effect (and
      (on-target ?b)
      (increase (total-cost) 0)
    )
  )
)
