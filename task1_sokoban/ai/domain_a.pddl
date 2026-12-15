(define (domain sokoban-model-a)
  (:requirements :strips :typing :action-costs)
  (:types cell box direction)

  (:predicates
    (at-robot ?c - cell)
    (at-box ?b - box ?c - cell)
    (clear ?c - cell)
    (adj ?c1 - cell ?c2 - cell ?d - direction)
    (is-sink ?c - cell)
    (removed ?b - box)
    (is-target ?c - cell)
    (on-target ?b - box)
  )

  (:functions (total-cost))

  (:action move
    :parameters (?from - cell ?to - cell ?d - direction)
    :precondition (and
      (at-robot ?from)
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

  (:action push
    :parameters (?r - cell ?bcell - cell ?to - cell ?b - box ?d - direction)
    :precondition (and
      (at-robot ?r)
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

  (:action push-to-sink
    :parameters (?r - cell ?bcell - cell ?sink - cell ?b - box ?d - direction)
    :precondition (and
      (at-robot ?r)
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
